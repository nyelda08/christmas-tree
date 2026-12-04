# ASCII 3D Christmas Tree

A rotating, growing, decorated Christmas tree rendered as colored ASCII (pygame + numpy).
It grows from nothing, then adds gifts, a garland, a star, blinking lights and ornaments,
with snow falling and a "MERRY CHRISTMAS" message typed at the end.

## Run (VS Code terminal, inside this folder)

Windows:
    py -m pip install pygame-ce numpy
    py christmas_tree.py

macOS / Linux:
    python3 -m pip install pygame-ce numpy
    python3 christmas_tree.py

## Controls
SPACE pause | R restart | C code panel on/off | S screenshot | ESC quit

## Options
    py christmas_tree.py --font 12        bigger text / window
    py christmas_tree.py --no-code        hide the scrolling code panel
    py christmas_tree.py --handle yourname  name shown in the HUD

## What's in it
- Tree builds itself out of random code characters that lock into place
- Decode wave sweeps up the tree every 7 seconds (after ~19s)
- 520 lights with 4 rotating patterns: sparkle, chase, rainbow, breathe (they glow onto nearby branches)
- Spinning faceted 3D star with orbiting sparkles and flares
- Two garlands, ornaments, candy canes, frost, gifts, snow, shooting stars
