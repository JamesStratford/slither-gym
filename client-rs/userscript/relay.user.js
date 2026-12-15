// ==UserScript==
// @name         Slither Gym relay
// @author       James Stratford
// @description  Forwards the game's server messages to the Rust slither-client and steers by its replies
// @match        http://slither.com/io
// @match        http://slither.io/*
// @run-at       document-end
// @grant        unsafeWindow
// @version      0.1.0
// ==/UserScript==

// The page keeps its own connection to the game server and runs the official client as usual;
// this script only listens to that connection and passes each message on, unchanged, to the Rust
// client (client-rs). Steering comes back as a heading and boost flag, applied through the same
// mouse and acceleration inputs a player uses. Disable gym/client/script.js while this one runs:
// both steer.
//
// Relay -> client  binary: each message the game server sent
//                  text:   {"type": "socket_opened", "server": socket URL} when the page opens a
//                          new game connection
// Client -> relay  {"type": "steer", "angle": radians, "boost": bool} | {"type": "release"}
//                  | {"type": "join_server", "ip": ..., "port": ...} to move to another server

const RELAY_URL = 'ws://127.0.0.1:10044';
// The game server to join, as { ip: '1.2.3.4', port: 444 }; null lets the game pick one. The Rust
// client's --server fills this in when it injects the script.
const FORCED_SERVER = null;
const RECONNECT_MS = 2000;
const STEER_DISTANCE = 300;      // virtual mouse distance from the head, in screen pixels
const MENU_PAUSE_MS = 1000;      // time on the menu before pressing Play again
const JOIN_TIMEOUT_MS = 15000;   // after pressing Play, how long to wait for our snake before pressing again

const pageWindow = typeof unsafeWindow !== 'undefined' ? unsafeWindow : window;

let relay = null;
let tappedSocket = null;
let steering = null; // {angle, boost} while the Rust client is steering
let forcedServer = FORCED_SERVER; // the client may move it with a join_server command

const relayOpen = () => relay && relay.readyState === WebSocket.OPEN;

const reportSocketOpened = (socket) => {
    relay.send(JSON.stringify({ type: 'socket_opened', server: socket.url }));
};

// Point Play at another server, and leave the current game if it is on a different one: the page
// returns to the menu and is sent back in, to the new server.
const joinServer = (ip, port) => {
    forcedServer = { ip, port };
    const target = `ws://${ip}:${port}/slither`;
    const socket = pageWindow.ws;
    if (socket && socket.readyState === WebSocket.OPEN && socket.url !== target) {
        console.log('[slither-relay] moving to', target);
        rejoinAfterMove = true; // press Play again even if no game has started here yet
        socket.close();
    }
};

const connectRelay = () => {
    relay = new WebSocket(RELAY_URL);
    relay.binaryType = 'arraybuffer';
    relay.addEventListener('open', () => {
        console.log('[slither-relay] connected to the Rust client');
        // Mid-game, the client missed this socket's opening; it resyncs from the next join.
        if (tappedSocket) reportSocketOpened(tappedSocket);
    });
    relay.addEventListener('message', (event) => {
        const command = JSON.parse(event.data);
        if (command.type === 'steer') steering = { angle: command.angle, boost: command.boost };
        if (command.type === 'release') steering = null;
        if (command.type === 'join_server') joinServer(command.ip, command.port);
    });
    relay.addEventListener('close', () => {
        steering = null;
        setTimeout(connectRelay, RECONNECT_MS);
    });
};

const tapGameSocket = (socket) => {
    if (!socket || socket === tappedSocket) return;
    tappedSocket = socket;
    if (relayOpen()) reportSocketOpened(socket);
    socket.addEventListener('message', (event) => {
        if (socket === tappedSocket && relayOpen()) relay.send(event.data);
    });
};

// connect() is the page's function that opens a game socket (and stores it in window.ws).
// Wrapping it lets us listen before the server's first message arrives.
const wrapConnect = () => {
    const originalConnect = pageWindow.connect;
    pageWindow.connect = function (...args) {
        const result = originalConnect.apply(this, args);
        tapGameSocket(pageWindow.ws);
        return result;
    };
};

const steer = () => {
    if (!steering) return;
    pageWindow.xm = Math.cos(steering.angle) * STEER_DISTANCE;
    pageWindow.ym = Math.sin(steering.angle) * STEER_DISTANCE;
    pageWindow.setAcceleration(steering.boost ? 1 : 0);
};

// After a death the page fades back to the menu; press Play the way a person would once it is
// back, but only while the Rust client is steering and only after a first game (or a move to
// another server, which leaves the game on purpose).
let hasPlayed = false;
let rejoinAfterMove = false;
let menuSince = null;
let playPressedAt = null;

const backAtMenu = () => pageWindow.dead_mtm === -1 && !pageWindow.want_play && !pageWindow.connecting;

// Press Play, pointing the game at the forced server first. The game's forceOnce lasts for a
// single join, so it is renewed before every press.
const pressPlay = () => {
    if (forcedServer) {
        if (typeof pageWindow.forceOnce === 'function') {
            pageWindow.forceOnce(forcedServer.ip, forcedServer.port);
        } else {
            console.warn('[slither-relay] the game has no forceOnce; it will pick its own server');
        }
    }
    pageWindow.play_btn.elem.onclick();
};

const pressPlayOnceBackAtMenu = () => {
    const joining = playPressedAt !== null && Date.now() - playPressedAt < JOIN_TIMEOUT_MS;
    if (!(hasPlayed || rejoinAfterMove) || !relayOpen() || joining || !backAtMenu()) {
        menuSince = null;
        return;
    }
    if (menuSince === null) menuSince = Date.now();
    if (Date.now() - menuSince < MENU_PAUSE_MS) return;
    menuSince = null;
    pressPlay();
    if (pageWindow.want_play) playPressedAt = Date.now();
};

const onRedraw = () => {
    const me = pageWindow.slither;
    if (!me || me.dead) {
        pressPlayOnceBackAtMenu();
        return;
    }
    hasPlayed = true;
    playPressedAt = null;
    steer();
};

const install = () => {
    if (typeof pageWindow.redraw !== 'function' || typeof pageWindow.connect !== 'function') {
        setTimeout(install, 500);
        return;
    }
    wrapConnect();
    tapGameSocket(pageWindow.ws);
    const originalRedraw = pageWindow.redraw;
    pageWindow.redraw = function (...args) {
        onRedraw();
        return originalRedraw.apply(this, args);
    };
    connectRelay();
    // Lets the Rust client's --browser launcher start the first game through the same path.
    pageWindow.slitherRelayPressPlay = pressPlay;
    console.log('[slither-relay] installed');
};

install();
