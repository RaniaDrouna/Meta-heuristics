"""
Neighbourhood operators (Chapter 3, section 4.2 "La recherche locale").

A *move* is a pair of positions (i, j) with i < j inside the permutation of
free cities. Two operators turn a move into a neighbouring solution:

  swap(i, j)   Exchange the cities at positions i and j.
               This is the neighbourhood used in the chapter's worked example
               ("swap(Vi, Vj), tous les swap possibles": 45 neighbours for
               10 cities  ->  C(19, 2) = 171 neighbours for our 19 free cities).

  2opt(i, j)   Reverse the sub-path perm[i..j]. This removes two edges and
               reconnects the tour with two others: exactly the
               Lin-Kernighan 2-edge exchange of Figures 3 and 4
               ("(i,j) and (k,l) replaced by (i,k) and (j,l); one of the two
               sub-paths always gets reverted").
"""
from __future__ import annotations

import random


def swap(perm: list[int], i: int, j: int) -> list[int]:
    p = perm[:]
    p[i], p[j] = p[j], p[i]
    return p


def two_opt(perm: list[int], i: int, j: int) -> list[int]:
    return perm[:i] + perm[i:j + 1][::-1] + perm[j + 1:]


OPERATORS = {"swap": swap, "2opt": two_opt}


def apply_move(perm: list[int], move: tuple[int, int], kind: str) -> list[int]:
    return OPERATORS[kind](perm, move[0], move[1])


def all_moves(m: int) -> list[tuple[int, int]]:
    """Every pair i<j among m positions: the *total* neighbourhood, m(m-1)/2 moves."""
    return [(i, j) for i in range(m - 1) for j in range(i + 1, m)]


def random_move(m: int, rng: random.Random) -> tuple[int, int]:
    i, j = rng.sample(range(m), 2)
    return (i, j) if i < j else (j, i)
