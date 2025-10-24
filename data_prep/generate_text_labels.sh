# REPLACE WITH YOURS
SAVE_DIR='/shared/share_mala/implicitbayes/dataset_files/MIND_data/large/'
INPUT_FILE='/shared/share_mala/implicitbayes/dataset_files/MIND_data/large/news_data_all.pt'

DEVICE=1
BATCH_SIZE=100
python generate_text_labels.py --save_name news_data_all_sentiment_and_formality_raw --device ${DEVICE} --batch_size ${BATCH_SIZE} \
    --save_dir $SAVE_DIR --input_file $INPUT_FILE
