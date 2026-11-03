"""
AlphaZero Interactive Chessboard Component for Streamlit.
Provides a modern drag-and-drop & click-to-move chessboard with legal move dots,
capture indicators, check highlights, pawn promotion modal, last-move/hint arrows,
and instant MCTS telemetry synchronization using Streamlit Custom Components v2 (CCv2).
"""

import json
from typing import Optional, Dict, Any, List
import chess
import chess.svg
import streamlit as st

# Cache piece SVGs for performance
PIECE_SVGS: Dict[str, str] = {
    sym: chess.svg.piece(chess.Piece.from_symbol(sym))
    for sym in ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k']
}

BOARD_HTML = """
<div class="chess-component-root">
  <div class="chess-board-wrapper" id="board-wrapper">
    <div id="chess-board-grid" class="board-grid"></div>
    <svg id="board-arrow-layer" class="arrow-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
      <defs>
        <marker id="marker-green" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#00E676" />
        </marker>
        <marker id="marker-cyan" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#00E5FF" />
        </marker>
      </defs>
    </svg>
    <div id="drag-ghost" class="drag-ghost"></div>
    <div id="promotion-overlay" class="promotion-overlay" style="display: none;"></div>
  </div>
</div>
"""

BOARD_CSS = """
:host {
  display: block;
  width: 100%;
}

.chess-component-root {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  width: 100%;
  user-select: none;
  -webkit-user-select: none;
  touch-action: none;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  padding: 4px 0 10px 0;
}

.chess-board-wrapper {
  position: relative;
  width: 100%;
  max-width: 440px;
  aspect-ratio: 1 / 1;
  border-radius: 12px;
  overflow: hidden;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5), 0 0 0 1px #30363D;
  background: #11141A;
}

.board-grid {
  display: grid;
  grid-template-columns: repeat(8, 1fr);
  grid-template-rows: repeat(8, 1fr);
  width: 100%;
  height: 100%;
}

.square {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  box-sizing: border-box;
  cursor: default;
  transition: background-color 0.15s ease;
}

.square.light {
  background-color: #2C3647;
}

.square.dark {
  background-color: #1A212D;
}

/* Coordinate Notation */
.coord-rank {
  position: absolute;
  top: 2px;
  left: 4px;
  font-size: 0.65rem;
  font-weight: 700;
  pointer-events: none;
  line-height: 1;
  z-index: 2;
}

.coord-file {
  position: absolute;
  bottom: 2px;
  right: 4px;
  font-size: 0.65rem;
  font-weight: 700;
  pointer-events: none;
  line-height: 1;
  z-index: 2;
}

.square.light .coord-rank, .square.light .coord-file {
  color: #8B949E;
}

.square.dark .coord-rank, .square.dark .coord-file {
  color: #586069;
}

/* Last Move Highlights */
.square.lastmove-light {
  background-color: #264e43 !important;
}

.square.lastmove-dark {
  background-color: #17382f !important;
}

/* Selected Square Glow */
.square.selected {
  background-color: rgba(0, 229, 255, 0.28) !important;
  box-shadow: inset 0 0 0 2px #00E5FF;
}

/* Drag Target Hover */
.square.drag-hover {
  box-shadow: inset 0 0 0 3px #00E676;
}

/* King in Check Glow */
.square.in-check {
  background: radial-gradient(circle, rgba(255, 82, 82, 0.8) 0%, rgba(255, 82, 82, 0.25) 60%, transparent 75%) !important;
  animation: check-pulse 1.4s infinite ease-in-out;
}

@keyframes check-pulse {
  0% { filter: drop-shadow(0 0 4px #FF5252); }
  50% { filter: drop-shadow(0 0 10px #FF1744); }
  100% { filter: drop-shadow(0 0 4px #FF5252); }
}

/* Legal Move Indicators */
.legal-dot {
  position: absolute;
  width: 28%;
  height: 28%;
  border-radius: 50%;
  background-color: rgba(0, 229, 255, 0.55);
  pointer-events: none;
  transition: transform 0.15s ease, background-color 0.15s ease;
  z-index: 4;
}

.square:hover .legal-dot {
  transform: scale(1.3);
  background-color: rgba(0, 229, 255, 0.9);
}

.legal-capture {
  position: absolute;
  width: 84%;
  height: 84%;
  border-radius: 50%;
  border: 4px solid rgba(255, 82, 82, 0.85);
  pointer-events: none;
  box-sizing: border-box;
  z-index: 4;
  animation: capture-pulse 1.2s infinite ease-in-out;
}

@keyframes capture-pulse {
  0% { transform: scale(0.96); opacity: 0.8; }
  50% { transform: scale(1.02); opacity: 1.0; }
  100% { transform: scale(0.96); opacity: 0.8; }
}

/* Pieces */
.piece-svg-container {
  width: 88%;
  height: 88%;
  display: flex;
  align-items: center;
  justify-content: center;
  pointer-events: none;
  transition: opacity 0.1s ease;
  z-index: 3;
}

.piece-svg-container svg {
  width: 100%;
  height: 100%;
  filter: drop-shadow(0 2px 5px rgba(0, 0, 0, 0.45));
}

.square.draggable {
  cursor: grab;
}

.square.draggable:active {
  cursor: grabbing;
}

/* Drag Ghost */
.drag-ghost {
  position: fixed;
  pointer-events: none;
  z-index: 9999;
  width: 54px;
  height: 54px;
  transform: translate(-50%, -50%);
  display: none;
  filter: drop-shadow(0 8px 20px rgba(0, 0, 0, 0.7));
}

.drag-ghost svg {
  width: 100%;
  height: 100%;
}

/* SVG Arrows */
.arrow-svg {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
  z-index: 6;
}

/* Promotion Modal */
.promotion-overlay {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  background: rgba(10, 14, 20, 0.75);
  backdrop-filter: blur(4px);
  z-index: 20;
  display: flex;
  align-items: center;
  justify-content: center;
}

.promotion-card {
  background: #161B22;
  border: 1px solid #30363D;
  border-radius: 12px;
  padding: 14px 18px;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.75);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
}

.promotion-card-title {
  font-size: 0.9rem;
  font-weight: 700;
  color: #F0F6FC;
}

.promotion-pieces {
  display: flex;
  gap: 10px;
}

.promo-option-btn {
  width: 50px;
  height: 50px;
  background: #21262D;
  border: 1px solid #30363D;
  border-radius: 8px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 4px;
  transition: all 0.15s ease;
}

.promo-option-btn:hover {
  background: #30363D;
  border-color: #00E5FF;
  transform: scale(1.1);
}

.promo-option-btn svg {
  width: 100%;
  height: 100%;
}

.promo-cancel-btn {
  background: transparent;
  border: none;
  color: #8B949E;
  font-size: 0.78rem;
  cursor: pointer;
  padding: 4px 8px;
  transition: color 0.15s ease;
}

.promo-cancel-btn:hover {
  color: #FF5252;
}
"""

BOARD_JS = """
export default function (component) {
  const { parentElement, data, setTriggerValue } = component;
  if (!parentElement || !data) return;

  const boardWrapper = parentElement.querySelector("#board-wrapper");
  const boardGrid = parentElement.querySelector("#chess-board-grid");
  const arrowLayer = parentElement.querySelector("#board-arrow-layer");
  const dragGhost = parentElement.querySelector("#drag-ghost");
  const promoOverlay = parentElement.querySelector("#promotion-overlay");

  if (!boardWrapper || !boardGrid || !arrowLayer || !dragGhost || !promoOverlay) return;

  const {
    pieces = {},
    is_human_turn = false,
    human_color = "White",
    flipped = false,
    legal_moves = [],
    last_move = null,
    hint_move = null,
    check_square = null,
    piece_svgs = {}
  } = data;

  // Sound generator (Web Audio API)
  function playAudio(isCapture) {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.connect(gain);
      gain.connect(ctx.destination);
      const now = ctx.currentTime;
      if (isCapture) {
        osc.frequency.setValueAtTime(340, now);
        osc.frequency.exponentialRampToValueAtTime(140, now + 0.09);
        gain.gain.setValueAtTime(0.18, now);
        gain.gain.exponentialRampToValueAtTime(0.01, now + 0.09);
        osc.start(now);
        osc.stop(now + 0.09);
      } else {
        osc.frequency.setValueAtTime(460, now);
        osc.frequency.exponentialRampToValueAtTime(200, now + 0.07);
        gain.gain.setValueAtTime(0.14, now);
        gain.gain.exponentialRampToValueAtTime(0.01, now + 0.07);
        osc.start(now);
        osc.stop(now + 0.07);
      }
    } catch (_) {}
  }

  // Files and Ranks layout
  const files = flipped
    ? ["h", "g", "f", "e", "d", "c", "b", "a"]
    : ["a", "b", "c", "d", "e", "f", "g", "h"];
  const ranks = flipped
    ? ["1", "2", "3", "4", "5", "6", "7", "8"]
    : ["8", "7", "6", "5", "4", "3", "2", "1"];

  // State
  let selectedSquare = null;
  let activeLegalTargets = [];
  let dragData = null;

  // Build grid squares
  boardGrid.innerHTML = "";
  const squareMap = {};

  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const file = files[c];
      const rank = ranks[r];
      const sq = file + rank;

      const fileIdx = file.charCodeAt(0) - 97;
      const rankIdx = parseInt(rank, 10) - 1;
      const isLight = (fileIdx + rankIdx) % 2 === 1;

      const sqEl = document.createElement("div");
      sqEl.className = `square ${isLight ? "light" : "dark"}`;
      sqEl.dataset.square = sq;

      // Coordinates
      if (c === 0) {
        const rankLabel = document.createElement("span");
        rankLabel.className = "coord-rank";
        rankLabel.textContent = rank;
        sqEl.appendChild(rankLabel);
      }
      if (r === 7) {
        const fileLabel = document.createElement("span");
        fileLabel.className = "coord-file";
        fileLabel.textContent = file;
        sqEl.appendChild(fileLabel);
      }

      // Last move styling
      if (last_move && (sq === last_move.from || sq === last_move.to)) {
        sqEl.classList.add(isLight ? "lastmove-light" : "lastmove-dark");
      }

      // Check styling
      if (check_square && sq === check_square) {
        sqEl.classList.add("in-check");
      }

      // Piece icon
      const pieceSym = pieces[sq];
      if (pieceSym && piece_svgs[pieceSym]) {
        const pieceContainer = document.createElement("div");
        pieceContainer.className = "piece-svg-container";
        pieceContainer.innerHTML = piece_svgs[pieceSym];
        sqEl.appendChild(pieceContainer);

        // Check if piece belongs to human player
        const isOwnPiece =
          (human_color === "White" && pieceSym === pieceSym.toUpperCase()) ||
          (human_color === "Black" && pieceSym === pieceSym.toLowerCase());

        if (is_human_turn && isOwnPiece) {
          sqEl.classList.add("draggable");
        }
      }

      // Pointer Event Listeners
      sqEl.onpointerdown = (e) => onSquarePointerDown(e, sq);

      boardGrid.appendChild(sqEl);
      squareMap[sq] = sqEl;
    }
  }

  // Draw Arrows (Last Move & Hint)
  drawArrows();

  // Helper to get square from client coords
  function getSquareFromCoords(clientX, clientY) {
    const rect = boardWrapper.getBoundingClientRect();
    if (
      clientX < rect.left ||
      clientX > rect.right ||
      clientY < rect.top ||
      clientY > rect.bottom
    ) {
      return null;
    }
    const c = Math.floor(((clientX - rect.left) / rect.width) * 8);
    const r = Math.floor(((clientY - rect.top) / rect.height) * 8);
    if (c < 0 || c > 7 || r < 0 || r > 7) return null;
    return files[c] + ranks[r];
  }

  // Pointer Down
  function onSquarePointerDown(e, sq) {
    if (!is_human_turn) return;

    const piece = pieces[sq];
    const isOwnPiece =
      piece &&
      ((human_color === "White" && piece === piece.toUpperCase()) ||
        (human_color === "Black" && piece === piece.toLowerCase()));

    if (isOwnPiece) {
      e.preventDefault();
      selectSquare(sq);

      dragData = {
        fromSq: sq,
        startX: e.clientX,
        startY: e.clientY,
        hasMoved: false,
        pointerId: e.pointerId,
        piece: piece
      };

      try {
        e.target.setPointerCapture(e.pointerId);
      } catch (_) {}

      window.addEventListener("pointermove", onWindowPointerMove);
      window.addEventListener("pointerup", onWindowPointerUp);
      window.addEventListener("pointercancel", onWindowPointerUp);
    } else if (selectedSquare && activeLegalTargets.includes(sq)) {
      // Direct click-to-move capture/move
      executeOrPromptMove(selectedSquare, sq);
    } else {
      clearSelection();
    }
  }

  // Pointer Move (Drag)
  function onWindowPointerMove(e) {
    if (!dragData) return;

    const dx = e.clientX - dragData.startX;
    const dy = e.clientY - dragData.startY;

    if (!dragData.hasMoved && (Math.abs(dx) > 3 || Math.abs(dy) > 3)) {
      dragData.hasMoved = true;
      // Show ghost piece
      if (piece_svgs[dragData.piece]) {
        dragGhost.innerHTML = piece_svgs[dragData.piece];
        dragGhost.style.display = "block";
      }
      // Dim original piece
      const origPieceEl = squareMap[dragData.fromSq]?.querySelector(".piece-svg-container");
      if (origPieceEl) origPieceEl.style.opacity = "0.25";
    }

    if (dragData.hasMoved) {
      dragGhost.style.left = `${e.clientX}px`;
      dragGhost.style.top = `${e.clientY}px`;

      // Highlight target square under pointer
      const hoverSq = getSquareFromCoords(e.clientX, e.clientY);
      Object.keys(squareMap).forEach((s) => {
        if (s === hoverSq && activeLegalTargets.includes(s)) {
          squareMap[s].classList.add("drag-hover");
        } else {
          squareMap[s].classList.remove("drag-hover");
        }
      });
    }
  }

  // Pointer Up (Drop or Click Finish)
  function onWindowPointerUp(e) {
    if (!dragData) return;

    window.removeEventListener("pointermove", onWindowPointerMove);
    window.removeEventListener("pointerup", onWindowPointerUp);
    window.removeEventListener("pointercancel", onWindowPointerUp);

    try {
      e.target.releasePointerCapture(dragData.pointerId);
    } catch (_) {}

    // Cleanup drag ghost and original piece opacity
    dragGhost.style.display = "none";
    dragGhost.innerHTML = "";
    const origPieceEl = squareMap[dragData.fromSq]?.querySelector(".piece-svg-container");
    if (origPieceEl) origPieceEl.style.opacity = "1";

    // Clear hover highlights
    Object.values(squareMap).forEach((el) => el.classList.remove("drag-hover"));

    const wasMoved = dragData.hasMoved;
    const fromSq = dragData.fromSq;
    const dropX = e.clientX;
    const dropY = e.clientY;
    dragData = null;

    if (wasMoved) {
      const toSq = getSquareFromCoords(dropX, dropY);
      if (toSq && activeLegalTargets.includes(toSq)) {
        executeOrPromptMove(fromSq, toSq);
      } else {
        clearSelection();
      }
    }
  }

  // Select square and calculate legal targets
  function selectSquare(sq) {
    clearSelection();
    selectedSquare = sq;
    squareMap[sq]?.classList.add("selected");

    // Filter legal moves starting from sq
    const prefix = sq;
    const matchingMoves = legal_moves.filter((m) => m.startsWith(prefix));
    activeLegalTargets = [...new Set(matchingMoves.map((m) => m.slice(2, 4)))];

    // Show dots and capture rings
    activeLegalTargets.forEach((targetSq) => {
      const targetEl = squareMap[targetSq];
      if (!targetEl) return;
      const isCapture = Boolean(pieces[targetSq]);
      if (isCapture) {
        const ring = document.createElement("div");
        ring.className = "legal-capture";
        targetEl.appendChild(ring);
      } else {
        const dot = document.createElement("div");
        dot.className = "legal-dot";
        targetEl.appendChild(dot);
      }
    });
  }

  // Clear Selection
  function clearSelection() {
    selectedSquare = null;
    activeLegalTargets = [];
    Object.values(squareMap).forEach((el) => {
      el.classList.remove("selected");
      el.classList.remove("drag-hover");
      const dot = el.querySelector(".legal-dot");
      if (dot) dot.remove();
      const cap = el.querySelector(".legal-capture");
      if (cap) cap.remove();
    });
  }

  // Execute Move or Show Pawn Promotion
  function executeOrPromptMove(fromSq, toSq) {
    const movingPiece = pieces[fromSq];
    const isPawn = movingPiece && movingPiece.toLowerCase() === "p";
    const promoRank = human_color === "White" ? "8" : "1";
    const isPromotion = isPawn && toSq.endsWith(promoRank);

    if (isPromotion) {
      showPromotionDialog(fromSq, toSq);
    } else {
      finalizeMove(fromSq + toSq);
    }
  }

  // Show Promotion Dialog
  function showPromotionDialog(fromSq, toSq) {
    const isWhite = human_color === "White";
    const promoPieces = isWhite ? ["Q", "R", "B", "N"] : ["q", "r", "b", "n"];
    const promoNames = { Q: "Queen", R: "Rook", B: "Bishop", N: "Knight", q: "Queen", r: "Rook", b: "Bishop", n: "Knight" };

    promoOverlay.innerHTML = "";
    promoOverlay.style.display = "flex";

    const card = document.createElement("div");
    card.className = "promotion-card";

    const title = document.createElement("div");
    title.className = "promotion-card-title";
    title.textContent = "Select Promotion Piece:";
    card.appendChild(title);

    const btnContainer = document.createElement("div");
    btnContainer.className = "promotion-pieces";

    promoPieces.forEach((sym) => {
      const btn = document.createElement("button");
      btn.className = "promo-option-btn";
      btn.title = promoNames[sym];
      btn.innerHTML = piece_svgs[sym] || sym;
      btn.onclick = () => {
        promoOverlay.style.display = "none";
        finalizeMove(fromSq + toSq + sym.toLowerCase());
      };
      btnContainer.appendChild(btn);
    });

    card.appendChild(btnContainer);

    const cancelBtn = document.createElement("button");
    cancelBtn.className = "promo-cancel-btn";
    cancelBtn.textContent = "✕ Cancel";
    cancelBtn.onclick = () => {
      promoOverlay.style.display = "none";
      clearSelection();
    };
    card.appendChild(cancelBtn);

    promoOverlay.appendChild(card);
  }

  // Finalize Move
  function finalizeMove(moveUci) {
    clearSelection();
    const toSq = moveUci.slice(2, 4);
    const isCapture = Boolean(pieces[toSq]);
    playAudio(isCapture);

    // Trigger Streamlit Rerun with the Move
    setTriggerValue("move", moveUci);
  }

  // Draw Directional Arrows for Last Move and Hint
  function drawArrows() {
    // Keep defs markers intact
    const existingDefs = arrowLayer.querySelector("defs");
    arrowLayer.innerHTML = "";
    if (existingDefs) arrowLayer.appendChild(existingDefs);

    function getSquareCenter(sq) {
      if (!sq || sq.length < 2) return null;
      const file = sq[0];
      const rank = sq[1];
      const c = files.indexOf(file);
      const r = ranks.indexOf(rank);
      if (c === -1 || r === -1) return null;
      return {
        x: c * 12.5 + 6.25,
        y: r * 12.5 + 6.25
      };
    }

    function addArrow(fromSq, toSq, color, markerId) {
      const p1 = getSquareCenter(fromSq);
      const p2 = getSquareCenter(toSq);
      if (!p1 || !p2) return;

      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const dist = Math.hypot(dx, dy);
      if (dist < 1) return;

      const ux = dx / dist;
      const uy = dy / dist;

      // Shorten line slightly so arrow head aligns nicely
      const sx = p1.x + ux * 2.5;
      const sy = p1.y + uy * 2.5;
      const ex = p2.x - ux * 2.5;
      const ey = p2.y - uy * 2.5;

      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      line.setAttribute("x1", sx);
      line.setAttribute("y1", sy);
      line.setAttribute("x2", ex);
      line.setAttribute("y2", ey);
      line.setAttribute("stroke", color);
      line.setAttribute("stroke-width", "2.4");
      line.setAttribute("stroke-linecap", "round");
      line.setAttribute("marker-end", `url(#${markerId})`);
      line.setAttribute("opacity", "0.85");

      arrowLayer.appendChild(line);
    }

    if (last_move && last_move.from && last_move.to) {
      addArrow(last_move.from, last_move.to, "#00E676", "marker-green");
    }

    if (hint_move && hint_move.from && hint_move.to) {
      addArrow(hint_move.from, hint_move.to, "#00E5FF", "marker-cyan");
    }
  }
}
"""

_COMPONENT_NAME = "alphazero_interactive_chess_board"
_CACHED_COMPONENT = None


def _get_board_component():
    """Lazily registers or retrieves the CCv2 component for the active runtime."""
    global _CACHED_COMPONENT
    need_register = False
    try:
        from streamlit.runtime import Runtime
        if Runtime.has_instance():
            reg = Runtime.instance().bidi_component_registry
            if reg is not None and reg.get(_COMPONENT_NAME) is None:
                need_register = True
    except Exception:
        need_register = True

    if _CACHED_COMPONENT is None or need_register:
        _CACHED_COMPONENT = st.components.v2.component(
            _COMPONENT_NAME,
            html=BOARD_HTML,
            css=BOARD_CSS,
            js=BOARD_JS,
        )
    return _CACHED_COMPONENT


def render_interactive_chess_board(
    board: chess.Board,
    flipped: bool = False,
    last_move: Optional[chess.Move] = None,
    hint_move: Optional[chess.Move] = None,
    is_human_turn: bool = True,
    human_color: str = "White",
    key: str = "alphazero_board_component"
) -> Any:
    """
    Renders an interactive, drag-and-drop & click-to-move chessboard.
    Returns the CCv2 ComponentResult containing transient `.move` trigger values.
    """
    comp = _get_board_component()
    # Build dictionary of square -> piece symbol
    pieces_map = {}
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece:
            pieces_map[chess.square_name(sq)] = piece.symbol()

    # Determine check square if any
    check_sq_name = None
    if board.is_check():
        king_sq = board.king(board.turn)
        if king_sq is not None:
            check_sq_name = chess.square_name(king_sq)

    # Convert moves to square names
    last_move_dict = None
    if last_move:
        last_move_dict = {
            "from": chess.square_name(last_move.from_square),
            "to": chess.square_name(last_move.to_square)
        }

    hint_move_dict = None
    if hint_move:
        hint_move_dict = {
            "from": chess.square_name(hint_move.from_square),
            "to": chess.square_name(hint_move.to_square)
        }

    payload = {
        "pieces": pieces_map,
        "is_human_turn": is_human_turn,
        "human_color": human_color,
        "flipped": flipped,
        "legal_moves": [m.uci() for m in board.legal_moves],
        "last_move": last_move_dict,
        "hint_move": hint_move_dict,
        "check_square": check_sq_name,
        "piece_svgs": PIECE_SVGS,
    }

    return comp(
        key=key,
        data=payload,
        on_move_change=lambda: None
    )
