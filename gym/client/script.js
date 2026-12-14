// ==UserScript==
// @name         Slither Gym bridge
// @author       James Stratford
// @description  Streams the visible game state to the slither-gym policy bridge and steers by its replies
// @match        http://slither.com/io
// @match        http://slither.io/*
// @run-at       document-end
// @grant        unsafeWindow
// @version      0.5.0
// ==/UserScript==

// Payload format is documented in gym/slither_gym/bridge.py. Field names below (slither,
// slithers, foods, pts, sc, sp, fpsls, fmlts, grd, flux_grd, nsp1...) are the game client's
// globals and may change between client versions.

const BRIDGE_URL = 'ws://127.0.0.1:10043';
const FRAMES_PER_DECISION = 8;   // the simulator decides 7.5 times per second
const VIEW_DISTANCE = 2500;      // covers the policy's view at its widest zoom (1700 radius, corners)
const STEER_DISTANCE = 300;      // virtual mouse distance from the head, in screen pixels
const AUTO_RESPAWN_MS = 3000;
const SPAWN_TIMEOUT_MS = 20000;  // retry if a respawn hasn't put us in a game by then
const DEFAULT_ARENA_RADIUS = 21600;
const SERVER_CONSTANTS = ['nsp1', 'nsp2', 'nsp3', 'mamu', 'spangdv', 'cst', 'default_msl', 'mscps', 'grd', 'flux_grd', 'protocol_version'];

const pageWindow = typeof unsafeWindow !== 'undefined' ? unsafeWindow : window;

let socket = null;
let awaitingReply = false;
let frame = 0;
let targetAngle = null;
let boost = false;
let constantsSent = false;

const connectBridge = () => {
    socket = new WebSocket(BRIDGE_URL);
    socket.addEventListener('open', () => console.log('[slither-gym] bridge connected'));
    socket.addEventListener('message', (event) => {
        const data = JSON.parse(event.data);
        if (data.type === 'action') {
            targetAngle = data.payload.angle;
            boost = data.payload.boost === 1;
        }
        awaitingReply = false;
    });
    socket.addEventListener('close', () => {
        console.log('[slither-gym] bridge disconnected, retrying');
        awaitingReply = false;
        setTimeout(connectBridge, 2000);
    });
};

const distanceSquared = (x1, y1, x2, y2) => (x1 - x2) ** 2 + (y1 - y2) ** 2;

const scoreOf = (snake) => {
    const segments = snake.sct + snake.rsc;
    return Math.floor((fpsls[segments] + snake.fam / fmlts[segments] - 1) * 15 - 5);
};

const bodyPoints = (snake) => {
    const points = snake.pts || [];  // physical body points, oldest first (gptz is render-only)
    const flat = [];
    // Newest (closest to the head) first, skipping parts that are fading out.
    for (let i = points.length - 1; i >= 0; i--) {
        if (points[i].dying) continue;
        flat.push(points[i].xx, points[i].yy);
    }
    return flat;
};

const describeSnake = (snake) => ({
    x: snake.xx, y: snake.yy, ang: snake.ang, sc: snake.sc, sp: snake.sp,
    score: scoreOf(snake), parts: bodyPoints(snake),
});

const visibleFoods = (me) => {
    const flat = [];
    const limit = VIEW_DISTANCE ** 2;
    for (let i = 0; i < foods.length; i++) {
        const food = foods[i];
        if (food && distanceSquared(food.xx, food.yy, me.xx, me.yy) < limit) {
            flat.push(food.xx, food.yy, food.sz);
        }
    }
    return flat;
};

const visibleSnakes = (me) => {
    const limit = (VIEW_DISTANCE * 2) ** 2;  // long bodies can reach into view from far heads
    return slithers
        .filter((snake) => snake && snake.id !== me.id && !snake.dead)
        .filter((snake) => distanceSquared(snake.xx, snake.yy, me.xx, me.yy) < limit)
        .map(describeSnake);
};

// The play area is a circle centred on (grd, grd); flux_grd is its current border radius.
const arenaDescription = () => {
    const center = typeof grd !== 'undefined' ? grd : DEFAULT_ARENA_RADIUS;
    const radius = typeof flux_grd !== 'undefined' && flux_grd ? flux_grd : center * 0.98;
    return { x: center, y: center, radius };
};

// Physics constants the server sent when we joined; the bridge checks them against the checkpoint.
const sendConstants = () => {
    const values = {};
    for (const name of SERVER_CONSTANTS) {
        if (typeof pageWindow[name] !== 'undefined') values[name] = pageWindow[name];
    }
    socket.send(JSON.stringify({ type: 'constants', payload: values }));
    constantsSent = true;
};

const sendState = () => {
    if (!socket || socket.readyState !== WebSocket.OPEN || awaitingReply) return;
    if (!constantsSent) sendConstants();
    awaitingReply = true;
    socket.send(JSON.stringify({
        type: 'state',
        payload: {
            arena: arenaDescription(),
            me: describeSnake(slither),
            snakes: visibleSnakes(slither),
            foods: visibleFoods(slither),
        },
    }));
};

const steer = () => {
    if (targetAngle === null) return;
    xm = Math.cos(targetAngle) * STEER_DISTANCE;
    ym = Math.sin(targetAngle) * STEER_DISTANCE;
    setAcceleration(boost ? 1 : 0);
};

// `slither` is also null while a game is still connecting, which takes several seconds:
// only rejoin after a death we saw, and leave a join in progress alone.
let playing = false;
let respawnStartedAt = null;

const rejoin = () => {
    respawnStartedAt = Date.now();
    connect();
};

const onDeath = () => {
    playing = false;
    targetAngle = null;
    constantsSent = false;
    if (typeof connect !== 'function') return;
    respawnStartedAt = Date.now();  // block the timeout retry until this rejoin has had its chance
    setTimeout(rejoin, AUTO_RESPAWN_MS);
};

const handleNotPlaying = () => {
    if (playing) {
        onDeath();
    } else if (respawnStartedAt !== null && Date.now() - respawnStartedAt > SPAWN_TIMEOUT_MS) {
        rejoin();
    }
};

const onRedraw = () => {
    if (!slither || slither.dead) {
        handleNotPlaying();
        return;
    }
    playing = true;
    respawnStartedAt = null;
    if (++frame % FRAMES_PER_DECISION === 0) sendState();
    steer();
};

const injectBot = () => {
    if (typeof redraw === 'undefined') {
        setTimeout(injectBot, 1000);
        return;
    }
    const originalRedraw = redraw;
    redraw = () => {
        onRedraw();
        originalRedraw();
    };
    window.onmousemove = null;
    connectBridge();
    console.log('[slither-gym] bot injected');
};

injectBot();
