
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import random
import numpy as np

intents = {
    "greeting" : {
        "patterns" : ["hi","hello","hey"],
        "responsess" : ["helloww!","hi there"]
        
        },
    "goodbye":{
        "patterns":["bye","see you later"],
        "responses":["bye bye","take care"]
        }
    
    }
sentences = []
labels = []
label_names = list(intents.keys())

for idx,tag in enumerate(label_names):
    for pattern in intents[tag][patterns]:
        sentences.append(pattern)
        labels.append(idx)
x=tf.constant(sentences)
y = tf.constant(labels)

vectorizer = layers.TextVectorization(
    max_tokens  = 1000,
    output_sequence_length = 10)

vectorizer.adapt(x)

# %%

model = keras.Sequential([
    vectorizer,
    layers.Embedding(1000,16),
    layers.GlobalAveragePooling1D(),
    layers.Dense(16,activation = 'relu'),
    layers.Dense(len(label_names),activation='softmax')])
model.compile(loss = "sparse_categorical_crossentropy",
              optimizer = "adam",
              metrics = ["accuracy"])
model.fit(x,y,epochs =200,verbose = 0)
print("training done")
def chatbot():
    print("chatbot")
    while True:
        userin = input("You: ")
        if userin.lower == "quit": print("bye bye"); break
        prediction = model.predict(tf.constant([userin]),verbose = 0)
        tag = label_names[np.argmax(prediction)]
        print("bot:",random.choice(intents[tag]["responses"]))
chatbot()