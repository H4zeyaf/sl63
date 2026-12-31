"""The starter kit's pull_donor.py with this mod's paths, so no kit.ini is needed.

  python -I mods/sl63/src/pull.py <car> [<car> ...]     -> mods/sl63/work/donors/<car>/   (the game is only read)
"""
import os, runpy, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/')
sys.path[:0] = [ROOT + '/src/starter-kit/tools', ROOT + '/src/car-tools']
import kit
kit.GAME = '<game folder>'
kit.S21BUILD = ROOT + '/tools/s21carloader-1.3/mods/s21carloader/s21build.exe'
kit.WORK = ROOT + '/mods/sl63/work'
for car in sys.argv[1:]:
    sys.argv = ['pull_donor.py', car] + (['--class', 'electric'] if car == 'schutzen' else [])
    try: runpy.run_path(ROOT + '/src/starter-kit/tools/pull_donor.py', run_name='__main__')
    except SystemExit as e: print(e)
    except Exception as e: print(car, 'failed:', repr(e))
