from dataset import train_ds

for images, labels in train_ds.take(1):

    print(images.shape)

    print(labels.shape)