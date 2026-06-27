import pickle
import numpy as np

from music21 import note, stream
from tensorflow.keras.models import load_model

model = load_model("model.h5")

with open("notes.pkl", "rb") as f:
    notes = pickle.load(f)

pitchnames = sorted(set(notes))

int_to_note = dict(
    (number, n)
    for number, n in enumerate(pitchnames)
)

sequence_length = 50

start = np.random.randint(
    0,
    len(notes) - sequence_length
)

pattern = notes[start:start + sequence_length]

prediction_output = []

for _ in range(100):

    prediction_input = [
        pitchnames.index(n)
        for n in pattern
    ]

    prediction_input = np.reshape(
        prediction_input,
        (1, len(prediction_input), 1)
    )

    prediction_input = prediction_input / float(len(pitchnames))

    prediction = model.predict(
        prediction_input,
        verbose=0
    )

    index = np.argmax(prediction)

    result = int_to_note[index]

    prediction_output.append(result)

    pattern.append(result)
    pattern = pattern[1:]

output_notes = []
offset = 0

for item in prediction_output:

    try:
        new_note = note.Note(item)
        new_note.offset = offset
        output_notes.append(new_note)
        offset += 0.5

    except:
        pass

midi_stream = stream.Stream(output_notes)

midi_stream.write(
    "midi",
    fp="output.mid"
)

print("Music Generated Successfully!")
print("output.mid saved")

