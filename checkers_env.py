"""
Basic Checkers game environment + Pygame GUI
- Uses numpy and pygame
- Provides CheckersEnv suitable for RL integration:
    - reset() -> state
    - step(move) -> next_state, reward, done, info
    - get_legal_moves() -> list of legal moves for current player
    - get_state() -> numpy array representation (canonical)
- GUI run if executed as main

Rules implemented:
- 8x8 board, dark squares used
- Standard moves and captures (forced capture rule)
- Multi-jump chaining
- Kinging when reaching opponent back row
- Simple reward: +1 win, -1 loss, 0 otherwise (you can change)
"""

import sys
import numpy as np
import pygame
from collections import deque, namedtuple

# ---- Constants ----
BOARD_SIZE = 8
EMPTY = 0
# White (1), Black (2)
WHITE = 1
BLACK = 2
# King flags by adding 2 (so white king = 3, black king = 4)
KING_ADD = 2

SQUARE_SIZE = 80  # px for pygame
HEADER_SIZE = 25
FPS = 30

# captures = list of positions captured
Move = namedtuple("Move", ["frm", "to", "captures"])

# ---- Utility functions ----


def in_bounds(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


def opponent(player):
    return BLACK if player == WHITE else WHITE


def is_king(piece_value):
    return piece_value in (WHITE + KING_ADD, BLACK + KING_ADD)


def base_color(piece_value):
    """Return WHITE or BLACK for piece_value, or 0 for empty"""
    if piece_value == EMPTY:
        return EMPTY
    if piece_value in (WHITE, WHITE + KING_ADD):
        return WHITE
    return BLACK

# ---- Game Logic / Environment ----


class CheckersEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        """Initialize the canonical starting board (8x8) and other state."""
        # Board representation:
        # 0 empty
        # 1 white piece, 3 white king
        # 2 black piece, 4 black king
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        # Place pieces on dark squares: top 3 rows black, bottom 3 rows white
        for r in range(3):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 1:
                    self.board[r, c] = BLACK
        for r in range(5, 8):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 1:
                    self.board[r, c] = WHITE
        # white moves "down" (toward decreasing row or increasing? we'll define)
        self.current_player = WHITE
        self.winner = None
        self.last_move = None
        self.move_count = 0
        return self.get_state()

    def get_state(self):
        """Return a canonical state representation as numpy array.
        We'll return (3, 8, 8) binary planes:
          - plane 0: white pieces (1 for men, 1 for kings too)
          - plane 1: black pieces
          - plane 2: kings (1 if king, else 0)
        And also current player as int attribute when needed.
        """
        p_white = (self.board == WHITE) | (self.board == WHITE + KING_ADD)
        p_black = (self.board == BLACK) | (self.board == BLACK + KING_ADD)
        p_king = (self.board == WHITE +
                  KING_ADD) | (self.board == BLACK + KING_ADD)
        state = np.stack([p_white.astype(np.int8), p_black.astype(
            np.int8), p_king.astype(np.int8)])
        return state

    def clone_board(self):
        return self.board.copy()

    def set_board(self, board):
        self.board = board.copy()

    # ---- Move generation ----
    def get_legal_moves(self, player=None):
        """Return a list of Move for current player (or specified). Enforce captures if available."""
        if player is None:
            player = self.current_player

        captures = []
        quiet_moves = []

        # directions: for white (1) we typically move upward? We'll define:
        # Convention: row 0 at top. White starts at bottom rows and moves up (decreasing row index).
        # So white regular directions: (-1, -1), (-1, +1)
        # black moves down: (+1, -1), (+1, +1)
        dirs_white = [(-1, -1), (-1, 1)]
        dirs_black = [(1, -1), (1, 1)]
        all_dirs = dirs_white + dirs_black

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                pv = int(self.board[r, c])
                if pv == EMPTY:
                    continue
                if base_color(pv) != player:
                    continue

                piece_is_king = is_king(pv)
                directions = all_dirs if piece_is_king else (
                    dirs_white if player == WHITE else dirs_black)

                # check captures (DFS for multi-jumps)
                def find_captures_from(brd, start_r, start_c, path_captures, visited):
                    found = []
                    pv_local = int(brd[start_r, start_c])
                    piece_king_local = is_king(pv_local)
                    directions_local = all_dirs if piece_king_local else (
                        dirs_white if base_color(pv_local) == WHITE else dirs_black)
                    any_jump = False
                    for dr, dc in directions_local:
                        mid_r, mid_c = start_r + dr, start_c + dc
                        land_r, land_c = start_r + 2*dr, start_c + 2*dc
                        if not (in_bounds(mid_r, mid_c) and in_bounds(land_r, land_c)):
                            continue
                        mid_val = int(brd[mid_r, mid_c])
                        land_val = int(brd[land_r, land_c])
                        if mid_val != EMPTY and base_color(mid_val) == opponent(base_color(pv_local)) and land_val == EMPTY:
                            # perform jump on a copied board to allow multi-jumps
                            any_jump = True
                            new_board = brd.copy()
                            new_board[land_r,
                                      land_c] = new_board[start_r, start_c]
                            new_board[start_r, start_c] = EMPTY
                            new_board[mid_r, mid_c] = EMPTY
                            # crown if needed (kinging)
                            if base_color(new_board[land_r, land_c]) == WHITE and land_r == 0:
                                new_board[land_r, land_c] = WHITE + KING_ADD
                            if base_color(new_board[land_r, land_c]) == BLACK and land_r == BOARD_SIZE - 1:
                                new_board[land_r, land_c] = BLACK + KING_ADD
                            # continue searching from landing square
                            further = find_captures_from(
                                new_board, land_r, land_c, path_captures + [(mid_r, mid_c)], visited)
                            if further:
                                for move in further:
                                    found.append(move)
                            else:
                                found.append(
                                    Move((r, c), (land_r, land_c), path_captures + [(mid_r, mid_c)]))
                    return found

                # gather captures for this piece
                piece_caps = find_captures_from(self.board, r, c, [], set())
                if piece_caps:
                    captures.extend(piece_caps)
                else:
                    # quiet moves
                    for dr, dc in directions:
                        nr, nc = r + dr, c + dc
                        if in_bounds(nr, nc) and self.board[nr, nc] == EMPTY:
                            quiet_moves.append(Move((r, c), (nr, nc), []))

        # If any capture exists, captures are mandatory
        if captures:
            # Optionally prefer longest capture (rule variants). For RL keep all captures.
            return captures
        return quiet_moves

    # ---- Move application ----
    def apply_move(self, move):
        """Apply a move to the board. Assumes move is legal. Returns info about captures performed."""
        sr, sc = move.frm
        tr, tc = move.to
        pv = int(self.board[sr, sc])
        self.board[tr, tc] = pv
        self.board[sr, sc] = EMPTY
        # remove captured pieces
        for (cr, cc) in move.captures:
            self.board[cr, cc] = EMPTY
        # kinging
        if base_color(self.board[tr, tc]) == WHITE and tr == 0:
            self.board[tr, tc] = WHITE + KING_ADD
        if base_color(self.board[tr, tc]) == BLACK and tr == BOARD_SIZE - 1:
            self.board[tr, tc] = BLACK + KING_ADD

    def step(self, move):
        """Take a move (Move namedtuple), switch player, return (state, reward, done, info).
        Reward scheme: simple terminal reward (+1 winner, -1 loser). Non-terminal reward 0.
        """
        legal = self.get_legal_moves(self.current_player)
        # we accept either an index or Move object
        if isinstance(move, int):
            if move < 0 or move >= len(legal):
                raise ValueError("Invalid move index")
            move = legal[move]
        elif not isinstance(move, Move):
            raise ValueError("Move must be Move or int index")

        self.apply_move(move)
        self.move_count += 1
        self.last_move = move

        # check game end
        done = False
        reward = 0
        # opponent legal moves next
        self.current_player = opponent(self.current_player)
        next_legal = self.get_legal_moves(self.current_player)
        # terminal: no legal moves for current player (the one just switched to)
        if not next_legal:
            done = True
            # winner is previous player
            self.winner = opponent(self.current_player)
            # positive for white, negative for black
            reward = 1 if self.winner == WHITE else -1
        # optionally implement draw rule (move_count > some threshold)
        if self.move_count > 400:
            done = True
            self.winner = None
            reward = 0

        return self.get_state(), reward, done, {"winner": self.winner, "last_move": self.last_move}

    def is_done(self):
        return self.winner is not None

    # ---- Convenience for RL: index-based move actions ----
    def legal_moves_to_actions(self):
        """Map legal moves to discrete actions. Since number of legal moves varies, for RL you can
        return a list; or implement a fixed action-space mapping externally.
        Here we return the list of moves (Move objects)."""
        return self.get_legal_moves()

    # ---- Helpers for CLI / debugging ----
    def pretty_print(self):
        mapping = {
            EMPTY: ".",
            WHITE: "w",
            WHITE + KING_ADD: "W",
            BLACK: "b",
            BLACK + KING_ADD: "B",
        }
        rows = []
        for r in range(BOARD_SIZE):
            row = []
            for c in range(BOARD_SIZE):
                row.append(mapping[int(self.board[r, c])])
            rows.append(" ".join(row))
        print("\n".join(rows))
        print(
            f"Player to move: {'WHITE' if self.current_player == WHITE else 'BLACK'}")

# ---- Simple Pygame GUI ----


class CheckersGUI:
    def __init__(self, env: CheckersEnv):
        pygame.init()
        self.env = env
        self.screen = pygame.display.set_mode(
            (BOARD_SIZE * SQUARE_SIZE, BOARD_SIZE * SQUARE_SIZE + HEADER_SIZE))
        pygame.display.set_caption("Checkers - Basic")
        self.clock = pygame.time.Clock()
        self.selected = None
        self.legal_moves = []
        self.font = pygame.font.SysFont(None, 24)

    def coord_to_rc(self, pos):
        x, y = pos
        c = x // SQUARE_SIZE
        r = (y - HEADER_SIZE) // SQUARE_SIZE
        return r, c

    def rc_to_center(self, r, c):
        return (c * SQUARE_SIZE + SQUARE_SIZE // 2, HEADER_SIZE + r * SQUARE_SIZE + SQUARE_SIZE // 2)

    def draw_board(self):
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                color = (234, 235, 208) if (r + c) % 2 == 0 else (119, 149, 86)
                pygame.draw.rect(
                    self.screen, color, (c * SQUARE_SIZE, r * SQUARE_SIZE + HEADER_SIZE, SQUARE_SIZE, SQUARE_SIZE))

    def draw_pieces(self):
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                pv = int(self.env.board[r, c])
                if pv == EMPTY:
                    continue
                center = self.rc_to_center(r, c)
                radius = SQUARE_SIZE // 2 - 8
                if base_color(pv) == WHITE:
                    outer_col = (240, 230, 140)  # light
                    inner_col = (255, 255, 255)
                else:
                    outer_col = (139, 69, 19)
                    inner_col = (0, 0, 0)
                pygame.draw.circle(self.screen, outer_col, center, radius)
                pygame.draw.circle(self.screen, inner_col, center, radius - 6)
                if is_king(pv):
                    # draw a crown-like mark (text K)
                    k_surf = self.font.render("K", True, (200, 0, 0))
                    rect = k_surf.get_rect(center=center)
                    self.screen.blit(k_surf, rect)

    def highlight_moves(self):
        # highlight legal moves from selected piece
        for move in self.legal_moves:
            if self.selected and move.frm == self.selected:
                tr, tc = move.to
                center = self.rc_to_center(tr, tc)
                pygame.draw.circle(self.screen, (0, 0, 255), center, 10)

        # highlight selected
        if self.selected:
            sr, sc = self.selected
            pygame.draw.rect(self.screen, (255, 0, 0), (sc * SQUARE_SIZE,
                             HEADER_SIZE + sr * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE), 4)

    def handle_click(self, pos):
        r, c = self.coord_to_rc(pos)
        if not in_bounds(r, c):
            return
        # if no selection, select if piece of current player
        pv = int(self.env.board[r, c])
        if self.selected is None:
            if pv != EMPTY and base_color(pv) == self.env.current_player:
                self.selected = (r, c)
                self.legal_moves = [
                    m for m in self.env.get_legal_moves() if m.frm == self.selected]
        else:
            # check if clicked on one of legal destinations
            chosen = None
            for i, m in enumerate(self.legal_moves):
                if m.to == (r, c):
                    chosen = m
                    break
            if chosen is not None:
                # apply move
                self.env.step(chosen)
                # after move, reset selection & recompute
                self.selected = None
                self.legal_moves = []
            else:
                # change selection if click on own piece
                if pv != EMPTY and base_color(pv) == self.env.current_player:
                    self.selected = (r, c)
                    self.legal_moves = [
                        m for m in self.env.get_legal_moves() if m.frm == self.selected]
                else:
                    # clear selection
                    self.selected = None
                    self.legal_moves = []

    def render(self):
        self.screen.fill((255, 255, 255))
        self.draw_board()
        self.draw_pieces()
        self.highlight_moves()
        # show status
        status = f"To move: {'WHITE' if self.env.current_player == WHITE else 'BLACK'}"
        surf = self.font.render(status, True, (0, 0, 0))
        self.screen.blit(surf, (5, 5))
        pygame.display.flip()

    def run(self):
        running = True
        while running:
            self.clock.tick(FPS)
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    self.handle_click(ev.pos)
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_r:
                        self.env.reset()
                        self.selected = None
                        self.legal_moves = []
            self.render()
            if self.env.winner is not None:
                # show winner for a short time then stop
                print("Game over. Winner:",
                      "WHITE" if self.env.winner == WHITE else "BLACK")
                # continue to display until window closed
        pygame.quit()


# ---- If run as a script: launch GUI ----
if __name__ == "__main__":
    env = CheckersEnv()
    gui = CheckersGUI(env)
    print("Starting Checkers GUI. Controls:")
    print(" - Click a piece to select, then click a highlighted square to move.")
    print(" - Press 'r' to reset.")
    gui.run()
