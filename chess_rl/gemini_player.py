"""
Gemini AI Chess Player Integration for AlphaZero Benchmarking.
Enables playing matches between Google Gemini LLM and the local AlphaZero GPU model.
Supports live API querying, structured JSON reasoning, move validation, and fallback handling.
"""

import os
import json
import re
import requests
from chess_rl.engine import Board, move_to_uci, uci_to_move
from chess_rl.selfplay import material

DEFAULT_GEMINI_KEY = "AIzaSyBpuAxk17hfN4VU6ffoQIgFOzvV2oXgCg4"

class GeminiChessPlayer:
    """
    Chess player powered by Google Gemini API.
    Prompts the LLM with legal moves, FEN, and board geometry to select optimal moves
    and explain its tactical reasoning.
    """
    def __init__(self, api_key=None, model_name="gemini-2.5-flash", temperature=0.2):
        self.api_key = api_key if (api_key and len(api_key.strip()) > 5) else (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or DEFAULT_GEMINI_KEY
        )
        self.model_name = model_name
        self.temperature = temperature

    def is_configured(self):
        """Returns True if a valid API key is present."""
        return bool(self.api_key and len(self.api_key.strip()) > 10)

    def select_move(self, board, move_history=None):
        """
        Queries Gemini to select a legal move from the current position.
        
        Returns:
            chosen_move (tuple): Internal move tuple (frm, to, promo).
            analysis (str): Tactical reasoning provided by Gemini.
            is_mock (bool): True if mock fallback was used.
        """
        legal_moves = board.legal_moves()
        if not legal_moves:
            return None, "No legal moves available.", False

        legal_ucis = [move_to_uci(m) for m in legal_moves]

        # If no API key configured, use simulated grandmaster reasoning
        if not self.is_configured():
            return self._mock_move(board, legal_moves, legal_ucis)

        # Build prompt for Gemini
        history_str = ", ".join(move_history[-6:]) if move_history else "Game start"
        turn_str = "White" if board.turn == "w" else "Black"
        
        prompt = f"""You are a Chess Grandmaster playing as {turn_str}.
Analyze the position and select your next move.

Position FEN: {board.fen()}
Turn to move: {turn_str}
Recent Moves: {history_str}
Legal Moves ({len(legal_ucis)} total): {', '.join(legal_ucis)}

Board Layout:
{str(board)}

Instructions:
1. Provide a brief 1-2 sentence tactical analysis.
2. Choose your best move strictly from the legal moves listed above.
3. Respond ONLY with a valid JSON object matching this schema:
{{
  "analysis": "your concise grandmaster reasoning here",
  "move": "<chosen_uci_move>"
}}
"""

        # Call Gemini API via REST
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "responseMimeType": "application/json"
            }
        }

        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=8)
            if resp.status_code == 200:
                data = resp.json()
                text_out = data["candidates"][0]["content"]["parts"][0]["text"]
                # Parse JSON
                parsed = json.loads(text_out)
                cand_move = parsed.get("move", "").strip().lower()
                analysis = parsed.get("analysis", "Solid positional play.")

                # Validate legality
                if cand_move in legal_ucis:
                    return uci_to_move(cand_move), analysis, False

                # Fallback: find any valid legal UCI in output
                for u in legal_ucis:
                    if u in text_out.lower():
                        return uci_to_move(u), f"Selected {u}. ({analysis})", False

                err_msg = f"Model proposed non-legal move '{cand_move}'"
            else:
                try:
                    err_json = resp.json()
                    err_msg = f"HTTP {resp.status_code}: {err_json.get('error', {}).get('message', resp.text[:80])}"
                except Exception:
                    err_msg = f"HTTP {resp.status_code}"
        except Exception as e:
            err_msg = f"Network: {str(e)[:60]}"

        # Fallback if API failed
        move, analysis, _ = self._mock_move(board, legal_moves, legal_ucis)
        return move, f"[{err_msg}] {analysis}", True

    def _mock_move(self, board, legal_moves, legal_ucis):
        """Simulated Grandmaster AI fallback if no API key is provided."""
        # 1-ply heuristic favoring captures and center control
        sign = 1 if board.turn == "w" else -1
        best_score = -1e9
        best_m = legal_moves[0]
        reason = "Developing pieces and controlling center squares."

        for m in legal_moves:
            nb = board.push(m)
            # Checkmate
            if nb.result() in ("1-0", "0-1"):
                return m, "Immediate checkmate opportunity identified!", True
            
            score = material(nb) * sign
            # Prefer central control
            to_sq = m[1]
            if to_sq in (27, 28, 35, 36):
                score += 0.3
            if score > best_score:
                best_score = score
                best_m = m

        chosen_uci = move_to_uci(best_m)
        if best_score > 0:
            reason = f"Tactical advantage seizing material via {chosen_uci}."
        elif best_m[1] in (27, 28, 35, 36):
            reason = f"Securing central pawn structure and opening lines with {chosen_uci}."
        else:
            reason = f"Solid positional move {chosen_uci} improving piece harmony."

        return best_m, reason, True
