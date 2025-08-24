# src/simulation/environments.py

"""
This file defines the ward layouts for the simulation.
ADDED: A new Nuffield layout for Phase 6 sensitivity analysis.
"""

# ============================================================================
# == Define Ward Layout Maps
# ============================================================================
# Legend:
# '#' = Wall, '.' = Corridor, 'P' = Patient Room, 'S' = Staff Room,
# 'T' = Treatment, 'E' = Entrance, 'N' = Nurse Station, 'C' = Supply Closet

LAYOUTS = {
    "Corridor": [
        "#######################",
        "#C.P.S.....N.......P.#",
        "#...................E.#",
        "#..P.T.............P..#",
        "#######################"
    ],
    "Nuffield": [
        "#######################",
        "#C.P.S...P.N.P...T..P.#", 
        ".............E........#"
    ],
    "Racetrack": [
        "####################",
        "#P................P#",
        "#.################.#",
        "#.C.S.N.T.E......#.#", 
        "#.################.#",
        "#P................P#",
        "####################"
    ],
    "Radial": [
        " C ",
        " # ",
        " # ",
        " # ",
        "#######",
        "#P.P.P#",
        "#.SNT.#", 
        "#P.E.P#",
        "#######"
    ],
    # --- ADDITION for Phase 6 ---
    "Nuffield_Bad_Staff_Room": [
        "#######################",
        "#S.P.C...P.N.P...T..P.#", # Moved 'S' to the far corner
        ".............E........#"
    ]
}

print("Environment layouts loaded.")
