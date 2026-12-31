# Mercedes-AMG SL 63, with Mansory kit

An add-on convertible. It's its own car and replaces nothing in the game.

**Features**
- Folding soft top with its own animation, including the two flaps behind the seats
- Active rear spoiler: rises at 65 km/h, lowers below 50, tilts further under hard braking
- Tail and brake lights as full light bars
- Working gauges and both dashboard screens
- Crash damage with scratches and dents, firmer than usual; hood, trunk lid and bumpers stay on
- Trim and finish options in the mod shop
- Handling tuned for fun, based on the Comet S2

**Mansory kit (mod shop)**
Vented hood, front bumper, rear bumper, side skirts, skirts with wide arches, carbon spoiler

**Requirements**
- GTA VI, Xbox Series 1.0.2.1
- [Valet 1.3](https://github.com/H4zeyaf/Valet/releases) or newer (not included)
- ViceHook or VISE for the car's name, and a menu to spawn it
- Made and tested on Tequila

**Credits**
- SL 63 model: Phaien (BeamNG mod)
- Mansory kit: from a model on Sketchfab
- s21, whose CarLoader Valet is built on

## Download and install
[AMG-SL63-GTA-VI-1.0.zip](AMG-SL63-GTA-VI-1.0.zip)

1. Close the game and back up your saves.
2. Install Valet by its own instructions.
3. Copy the `mods` folder of the zip into your layer's folder.
4. Start the game. Spawn the car by its name, `sl63` (in Kerosene: F4, Spawner, Spawn by Hash).

Before uninstalling: if you own the car or its parts, get rid of them first and save. The zip's README has the settings and the rest.

Free for private use. No re-uploads, no selling: see [LICENSE.txt](LICENSE.txt).

## Source

| Folder | What |
|---|---|
| `mods/sl63/src` | The SL63's own scripts: parts, soft top, build, crash structure, lights, gauges, seats, Mansory kit, checks, packing |
| `src/car-tools`, `mods/amg-gt63/src` | Shared tools they use (model format, dent zones, joints, sheets), and the plugin's C code |
| `meshes` | The car's and the kit's shapes as the build starts from them (`python unpack.py`) |
| `mods/sl63/builds/start` | The roof movement, lamp list and spoiler numbers the build takes over |

**This isn't a one-command build.** No file of the game is here. You need your own copy of GTA VI (Xbox Series 1.0.2.1), the donor files taken out of it (Zion Cabrio `zion2` into `mods/sl63/work/donors/zion2`, others the scripts name) with s21's `s21build.exe --get`, Python with numpy, scipy and Pillow, and gcc. Paths like `<game folder>` in the scripts are yours to fill in. Scripts run from the repository's root; `mods/sl63/src/build.sh` builds the three models, `pack.sh` makes the game folder. The add-on car loader is [Valet](https://github.com/H4zeyaf/Valet).

The pictures under `mods/sl63/source` and the shapes come from the BeamNG mod and the Sketchfab kit; their makers keep their rights. Only unpickle the mesh files you got from this repository.
