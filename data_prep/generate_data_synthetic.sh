# REPLACE WITH YOURS
datadir=/shared/share_mala/implicitbayes/dataset_files/synthetic_data/binary_context/

N=1000; D_eval=10000; D=10000
one_X_per_col=False
flip=True
method='0111_logistic'
dimX=5
extra=' --D_extra 70000'
python generate_synthetic_data_context.py --datadir $datadir --D $D --N $N --D_eval $D_eval --method $method --one_X_per_col $one_X_per_col --dimX $dimX --flip $flip $extra
