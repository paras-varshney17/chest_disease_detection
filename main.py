import tensorflow as tf
from tensorflow import keras

#preparing data
batch_size = 32
img_size = (224, 224)

class_names = ['covid19','normal','pneumonia','tuberculosis']

# Load datasets
train = tf.keras.utils.image_dataset_from_directory(
    'dataset/train',
    image_size=img_size,
    label_mode='int',
    batch_size=batch_size
)

val = tf.keras.utils.image_dataset_from_directory(
    'dataset/val',
    image_size=img_size,
    label_mode='int',
    batch_size=batch_size
)

test = tf.keras.utils.image_dataset_from_directory(
    'dataset/test',
    image_size=img_size,
    label_mode='int',
    batch_size=batch_size
)
def format_image(image,label):
    image=tf.cast(image,tf.float32)
    image=(image/127.5)-1
    image = tf.image.resize(image, (224, 224))
    return image, label

train=train.map(format_image)
test=test.map(format_image)
val=val.map(format_image)

epochs=10

#creating model
base_model=keras.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights='imagenet')
base_model.trainable=False

average_layer=keras.layers.GlobalAveragePooling2D()
prediction_layer=keras.layers.Dense(4,activation='softmax')

model=keras.Sequential([base_model,average_layer,prediction_layer])
model.compile(optimizer='adam',loss=keras.losses.SparseCategoricalCrossentropy(),metrics=['accuracy'])

model.fit(train,epochs=epochs,validation_data=val)
test_loss,test_acc=model.evaluate(test)
print("test accuracy:",test_acc)

model.save('chest_disease_detection.h5')


