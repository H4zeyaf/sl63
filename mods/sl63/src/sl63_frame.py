"""What the SL63's scripts share: how the BeamNG car lies in the donor's frame, and where the soft top folds."""
import os
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/')
DONOR = ROOT + '/mods/sl63/work/donors/zion2'; VIRT = 654768, 402240, 476640          # far, near, middle (donor.json, the far one corrected by virt.py)
# BeamNG: front at -Y, left at +X. The game: front at +Y. The mod is a little under the real car's size: scaled up
S = 1.035; TURN = np.array([-1., -1., 1.]); MOVE = np.array([0, .007, -.411])
def game(v): return np.asarray(v, float) * TURN * S + MOVE
def gy(y): return -y * S + MOVE[1]          # a BeamNG y or z in the game's frame, to write places down
def gz(z): return z * S + MOVE[2]
# the soft top: what moves (sl63_roof.py) and the joint of the Zion that carries it. All of them have tracks in the Zion's clip and hang on joints that stand still
JOINT = {'front': 'SoftTop_02', 'rear of it': 'SoftTop_03', 'tucked': 'SoftTop_04', 'above it': 'SoftTop_05', 'window': 'SoftTop_06', 'corner_l': 'SoftTop_07', 'corner_r': 'SoftTop_08', 'fold': 'top_frame_rear_mesh',
         'frame': 'top_frame_mid_mesh', 'flap_l': 'tension_frame_front_mesh', 'flap_r': 'tension_frame_front_2_mesh', 'lid': 'roof_cover_ctrl', 'rail': 'frame_top_front_mesh', 'link': 'frame_base_mesh',
         'arm': 'frame_base', 'upper': 'top_frame_rear', 'cyl': 'tension_bow', 'rod': 'roof_latch', 'farm_l': 'top_frame_mid', 'farm_r': 'tension_frame_rear_upper'}
FOLD = .40, .56          # where the cloth bends over behind the front panel (y): one soft curve, no edge (the author: on the real car it is all cloth)
# the linkage at both sides, closed (y, z): fitted to the rails in the video with every piece as stiff as it is (mods/sl63/README.md). base: on the body, elbow: arm, upper arm and link meet, knee: link and rail, panel_*: on the front panel
LINK = dict(base=(1.019, .915), elbow=(.888, 1.082), knee=(.569, 1.207), panel_arm=(.381, 1.194), panel_rail=(.292, 1.235), lever=(0.9398, 0.9037), cylinder=(1.039, .775), cylinder_length=.102, rod_length=.124)
FLAP_WAY = np.array([          # the left flap after the second video (video_flap.py): where it is on its swing | turn (axis x angle) | its middle (less far out on its way over the body's edge than measured: its arm ran through the trim, work/arm_clear.py)
    # with the top up it stays raised and turned in over the rear seats, all the time, and swings from there (the author: it must not sink into the body). Of all such places one that the folding top never comes nearer than 22 mm to: work/park_search.py
    (1.850, 0.0634, 0.2413, 1.2913, 0.3358, 0.9672, 1.1475),
    (2.187, 0.4164, 0.2474, 1.4981, 0.4567, 1.2043, 1.1768),
    (2.250, 0.4854, 0.2535, 1.3275, 0.5505, 1.2317, 1.1873),
    (2.297, 0.5234, 0.2497, 1.1574, 0.6032, 1.2428, 1.1808),
    (2.344, 0.5016, 0.2360, 0.9730, 0.6194, 1.2374, 1.1759),
    (2.391, 0.4533, 0.1200, 0.7429, 0.6288, 1.2305, 1.1696),
    (2.437, 0.4004, -0.0200, 0.4486, 0.6241, 1.2131, 1.1363),
    (2.500, 0.1449, -0.0756, 0.2172, 0.6290, 1.1720, 1.1284),
    (2.562, 0.0943, -0.0607, -0.0761, 0.6341, 1.1380, 1.1358),
    (2.688, 0.0408, -0.0521, -0.0077, 0.6343, 1.1502, 1.1376),
    (3.000, 0.0000, 0.0000, 0.0000, 0.6079, 1.1576, 1.0089)])
FLAP_ARM = dict(pin=(.655, 1.055, .985), foot=(.600, 1.17, .42), length=.40)          # its arm: the pin under the closed flap, the point deep in the body it always leans to 
def turned(w):
    a = np.linalg.norm(w); x, y, z = np.asarray(w) / a; K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def parked(v, side=1, normal=False):
    """from the closed flap's place to where it waits (BeamNG frame). side: 1 left, -1 right"""
    v = np.asarray(v, float) * [side, 1, 1]; R = turned(FLAP_WAY[0, 1:4]); v = v @ R.T if normal else (v - FLAP_WAY[-1, 4:]) @ R.T + FLAP_WAY[0, 4:]; return v * [side, 1, 1]
COVER_DROP = .30          # the lid waits this far under its place while the top is up
LEVELS = np.array([.18, .24, .32, .42, .55, .70, .85, 1.])          # how bright a part of a lamp can be, as a share of the brightest
