# Dataset folder

Put the Kaggle "Dogs vs Cats" images here (see the main README.md for download steps).

Either layout works:

    dataset/train/cat.0.jpg, cat.1.jpg ... dog.0.jpg, dog.1.jpg ...

or

    dataset/cats/*.jpg
    dataset/dogs/*.jpg

Images whose file name starts with "cat"/"dog", or that sit in a folder whose
name starts with "cat"/"dog", are used. Everything else is ignored.
