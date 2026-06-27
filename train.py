import pickle
import numpy as np



from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

with open("notes.pkl", "rb") as f:
    notes = pickle.load(f)

if len(notes) < 150:
    print("Dataset too small. Add more MIDI files.")
    exit()

pitchnames = sorted(set(notes))

note_to_int = dict(
    (note, number)
    for number, note in enumerate(pitchnames)
)

sequence_length = 50

network_input = []
network_output = []

for i in range(len(notes) - sequence_length):
    sequence_in = notes[i:i + sequence_length]
    sequence_out = notes[i + sequence_length]

    network_input.append(
        [note_to_int[n] for n in sequence_in]
    )

    network_output.append(
        note_to_int[sequence_out]
    )

n_patterns = len(network_input)

network_input = np.reshape(
    network_input,
    (n_patterns, sequence_length, 1)
)

network_input = network_input / float(len(pitchnames))

model = Sequential()

model.add(
    LSTM(
        128,
        input_shape=(network_input.shape[1],
                     network_input.shape[2])
    )
)

model.add(Dropout(0.3))

model.add(Dense(128, activation="relu"))

model.add(
    Dense(
        len(pitchnames),
        activation="softmax"
    )
)

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam"
)

model.summary()

model.fit(
    network_input,
    np.array(network_output),
    epochs=20,
    batch_size=32
)

model.save("model.h5")

print("\nTraining Complete!")
print("model.h5 saved")

