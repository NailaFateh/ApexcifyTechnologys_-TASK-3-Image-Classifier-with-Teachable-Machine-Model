import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# 1. Dataset ka Rasta (Correct Path according to your image)
# Naila, aapka folder 'Dataset' hai to wahi likha hai
data_dir = "Dataset" 

# 2. Images ko AI ke liye tayyar karna
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_generator = datagen.flow_from_directory(
    data_dir, 
    target_size=(224, 224), 
    batch_size=32, 
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    data_dir, 
    target_size=(224, 224), 
    batch_size=32, 
    class_mode='categorical',
    subset='validation'
)

# 3. MobileNetV2 Model (Logic: Emotions pehchanne ke liye pre-trained dimaag)
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# 4. Model ko Compile karna
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 5. Training shuru (Sirf 3 Epochs taake system hang na ho)
print("AI Emotions (Happy, Sad, Neutral) seekhna shuru kar raha hai...")
model.fit(train_generator, validation_data=val_generator, epochs=10)

# 6. Save the Model
model.save("emotion_classifier.h5")
print("Mubarak ho Naila! Model save ho gaya: emotion_classifier.h5")