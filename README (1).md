# MNIST data
Dataset authors: Yann LeCun, Corinna Cortes and Christopher J.C. Burges.
Original site: http://yann.lecun.com/exdb/mnist/
Mirror: https://storage.googleapis.com/cvdf-datasets/mnist/
Dataset documentation: https://www.tensorflow.org/datasets/catalog/mnist
Dataset card and licensing information: https://huggingface.co/datasets/ylecun/mnist

The four original gzip-compressed IDX files are included for convenient offline training.
The data loader validates each against the known MD5 checksum and IDX magic/size.
Train and test are not mixed: validation is carved from the official training set.

Repository distribution: the raw gzip files are omitted; run the provided data
loader/training command to retrieve and checksum them. Trained model and
exported vectors remain included.
