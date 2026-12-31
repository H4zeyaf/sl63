# the three models from work/pkl/parts.pkl (with sl63_wreck.py's crash structure), written at the same time.   bash mods/sl63/src/build.sh mods/sl63/builds/NN-name/models
O=$1; W=mods/sl63/work; P="python -I mods/sl63/src/sl63_build.py $W/pkl/wreck.pkl $O"; mkdir -p $O; rm -f $O/zion2*.zft
python -I mods/sl63/src/sl63_wreck.py $W/pkl/open.pkl $W/pkl/parts.pkl $W/pkl/wreck.pkl > $W/wreck.log 2>&1 || { tail -5 $W/wreck.log; exit 1; }
$P shapes > $W/b0.log 2>&1 || { tail -5 $W/b0.log; exit 1; }
$P far > $W/b1.log 2>&1 & $P _hi > $W/b2.log 2>&1 & $P _mid > $W/b3.log 2>&1 & wait; cat $W/b[0-3].log > $W/build.log
ls $O/zion2.zft $O/zion2_hi.zft $O/zion2_mid.zft > /dev/null && ! grep -B5 Traceback -A20 $W/build.log && grep -E "whole car|level 0|fullest|zft:|section, mat" $W/build.log | cut -c1-600
