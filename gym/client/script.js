// ==UserScript==
// @name         Slither Gym bridge
// @author       James Stratford
// @description  Streams the visible game state to the slither-gym policy bridge and steers by its replies
// @match        http://slither.com/io
// @match        http://slither.io/*
// @run-at       document-end
// @grant        unsafeWindow
// @version      0.8.0
// ==/UserScript==

// Payload format is documented in gym/slither_gym/bridge.py. Field names below (slither,
// slithers, foods, pts, sc, sp, fpsls, fmlts, grd, flux_grd, nsp1...) are the game client's
// globals and may change between client versions.

const BRIDGE_URL = 'ws://127.0.0.1:10043';
const DEFAULT_DECISION_MS = 133; // until the bridge says how often its checkpoint decides
const VIEW_DISTANCE = 2500;      // covers the policy's view at its widest zoom (1700 radius, corners)
const STEER_DISTANCE = 300;      // virtual mouse distance from the head, in screen pixels
const MENU_PAUSE_MS = 1000;      // time on the menu before pressing Play again
const JOIN_TIMEOUT_MS = 15000;   // after pressing Play, how long to wait for our snake before pressing again
const DEFAULT_ARENA_RADIUS = 21600;
const SERVER_CONSTANTS = ['nsp1', 'nsp2', 'nsp3', 'mamu', 'spangdv', 'cst', 'default_msl', 'mscps', 'grd', 'flux_grd', 'protocol_version'];

const pageWindow = typeof unsafeWindow !== 'undefined' ? unsafeWindow : window;

let socket = null;
let awaitingReply = false;
let decisionMs = DEFAULT_DECISION_MS;
let teamServer = null;  // with the bridge's --team: the server every tab should play on
let lastSentAt = 0;
let targetAngle = null;
let boost = false;
let constantsSent = false;

const connectBridge = () => {
    socket = new WebSocket(BRIDGE_URL);
    socket.addEventListener('open', () => {
        console.log('[slither-gym] bridge connected');
        socket.send(JSON.stringify({ type: 'hello' }));
    });
    socket.addEventListener('message', (event) => {
        const data = JSON.parse(event.data);
        if (data.type === 'action') {
            targetAngle = data.payload.angle;
            boost = data.payload.boost === 1;
            if (data.payload.decision_ms) decisionMs = data.payload.decision_ms;
            if (data.payload.team_server) joinTeamServer(data.payload.team_server);
            awaitingReply = false;
        }
        if (data.type === 'join') joinTeamServer(data.payload);
    });
    socket.addEventListener('close', () => {
        console.log('[slither-gym] bridge disconnected, retrying');
        awaitingReply = false;
        setTimeout(connectBridge, 2000);
    });
};

// The client connects to a forced server on its next Play; until then this tab stays where it is.
const joinTeamServer = (server) => {
    if (teamServer && teamServer.ip === server.ip && teamServer.po === server.po) return;
    teamServer = server;
    console.log(`[slither-gym] team plays on ${server.ip}:${server.po}; joining on the next game`);
    forceTeamServer();
};

const forceTeamServer = () => {
    if (teamServer && typeof pageWindow.forceOnce === 'function') pageWindow.forceOnce(teamServer.ip, teamServer.po);
};

const currentServer = () => {
    const server = pageWindow.bso;
    return server && server.ip ? { ip: server.ip, po: server.po } : null;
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
    id: snake.id, x: snake.xx, y: snake.yy, ang: snake.ang, sc: snake.sc, sp: snake.sp,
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
    lastSentAt = performance.now();
    socket.send(JSON.stringify({
        type: 'state',
        payload: {
            arena: arenaDescription(),
            me: describeSnake(slither),
            snakes: visibleSnakes(slither),
            foods: visibleFoods(slither),
            server: currentServer(),
        },
    }));
};

const steer = () => {
    if (targetAngle === null) return;
    xm = Math.cos(targetAngle) * STEER_DISTANCE;
    ym = Math.sin(targetAngle) * STEER_DISTANCE;
    setAcceleration(boost ? 1 : 0);
};

// After a death the client fades back to the menu and only then resets dead_mtm to -1. A join
// started before that is undone when the fade finishes, so press Play the way a person would once
// the menu is back: the client connects by itself. Only after a first game, so loading the page
// doesn't start one.
let hasPlayed = false;
let menuSince = null;
let playPressedAt = null;  // between a finished join and our snake appearing, the game also looks idle

const backAtMenu = () => pageWindow.dead_mtm === -1 && !pageWindow.want_play && !pageWindow.connecting;

const pressPlayOnceBackAtMenu = () => {
    const joining = playPressedAt !== null && Date.now() - playPressedAt < JOIN_TIMEOUT_MS;
    if (!hasPlayed || joining || !backAtMenu()) {
        menuSince = null;
        return;
    }
    if (menuSince === null) menuSince = Date.now();
    if (Date.now() - menuSince < MENU_PAUSE_MS) return;
    menuSince = null;
    forceTeamServer();  // the client clears a forced server once it has connected
    pageWindow.play_btn.elem.onclick();
    // The click is ignored while the button is disabled; then the next pause tries again.
    if (pageWindow.want_play) playPressedAt = Date.now();
};

const onRedraw = () => {
    if (!slither || slither.dead) {
        targetAngle = null;
        constantsSent = false;
        pressPlayOnceBackAtMenu();
        return;
    }
    hasPlayed = true;
    playPressedAt = null;
    // Paced by the clock, not by frames: redraw runs at the monitor's refresh rate.
    if (performance.now() - lastSentAt >= decisionMs) sendState();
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
