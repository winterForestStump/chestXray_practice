# chestXray_practice

## The streamlit app
* Visit the **https://chestxraypractice.streamlit.app/**
* The app is for practising in reading the chest X-rays images
* Under 'Select the area' button there is an option to select the area of anomaly.
* Chest X-ray reading practice and annotation (NIH ChestX-ray14).
* On top of the page you can choose between English and Russian languages.
* Full dataset isn't uploaded in advance. The app reads individual images straight from the zip files on Hugging Face, 20 at a time. When 7 images are left in a chunk, it starts fetching the next 20 in the background.
* An image can have several findings, so you select all that apply and then press "Check answer".
* When select the area each image gets one file, such as segmentation_results/00000001_000.txt, on the results branch. Every response adds one line with the image name, dataset diagnosis, the user's labels, the areas with their labels and pixel coordinates, the time and a random session ID. Answers without areas are saved too.
* Answers are saved when the user presses "Check answer", before the correct label appears, so seeing it can't influence their boxes.
* Each visitor gets their own shuffle of all 112,120 images, with no repeats until they've seen them all, followed by a newly shuffled second round. To keep their place, they need to bookmark the page; opening the plain link starts a new shuffle.
* The selection tool relies on mouse dragging, so it will probably not work well on phones.
* The first load will be slower, because random images come from all 12 zip files.

## Image dataset
* Dataset download: [alkzar90/NIH-Chest-X-ray-dataset](https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset)
* NIH download site: https://nihcc.app.box.com/v/ChestXray-NIHCC
* The data is provided by the NIH Clinical Center.

## Citation
```bibtex
@inproceedings{Wang_2017,
  author    = {Xiaosong Wang and Yifan Peng and Le Lu and Zhiyong Lu and Mohammadhadi Bagheri and Ronald M. Summers},
  title     = {{ChestX-Ray8}: Hospital-Scale Chest {X}-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases},
  booktitle = {2017 {IEEE} Conference on Computer Vision and Pattern Recognition ({CVPR})},
  publisher = {IEEE},
  year      = {2017},
  month     = jul,
  doi       = {10.1109/CVPR.2017.369},
  url       = {https://doi.org/10.1109/CVPR.2017.369}
}
```

