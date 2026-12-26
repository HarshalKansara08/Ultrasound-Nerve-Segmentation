# Ultrasound-Nerve-Segmentation
A Neural Network implementation of UNET model for Brachial Plexus Nerve Segmentation from its ultrasound images. 
Kaggle URL for data: https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/data


**__Steps__**

-Make the following folder structure:

--USNS/

--USNS/data/splits/

--USNS/data/test_arr/

--USNS/data/test_pred_arr/

--USNS/data/train_arr/

--USNS/data/train_mask_arr/

--USNS/model/


**Train and Test pictures will be given in data**

--USNS/data/train/

--USNS/data/test/

<1> Run the import_data_script.py from 'USNS/'
<2> Run the train_val_split.py from 'USNS/'
<3> Run unet_model.ipynb from 'USNS/'

***The gradient descent path for model will be stored in 'USNS/model/'

***The test masks predictions will be stored in 'USNS/data/test_pred_arr/'
