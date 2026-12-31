"""The kit on our car, before anything is built.  python -I mods/sl63/src/mansory_view.py <kit.pkl> <out .pkl for roof_look.py> <parts joined by + or none> [ours to leave out: bones]"""
import pickle, sys
K = pickle.load(open(sys.argv[1], 'rb')); D = pickle.load(open('mods/sl63/work/pkl/wreck.pkl', 'rb')); gone = set(sys.argv[4].split('+')) if len(sys.argv) > 4 else set()
P = [p for p in D['parts'] if p['bone'] not in gone and (p['bone'], str(p['surf'])) not in {tuple(x.split(':')) for x in gone if ':' in x}]
for n in ([] if sys.argv[3] == 'none' else sys.argv[3].split('+')): P += [dict(p, bone='chassis') for p in K[n]]
pickle.dump(dict(parts=P), open(sys.argv[2], 'wb'))
