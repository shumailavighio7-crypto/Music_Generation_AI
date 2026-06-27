from music21 import converter, instrument, note, chord
import pickle
import glob

notes = []

files = glob.glob("dataset/*.mid")

if len(files) == 0:
    print("No MIDI files found in dataset folder!")
    exit()

for file in files:
    try:
        print(f"Reading: {file}")

        midi = converter.parse(file)

        parts = instrument.partitionByInstrument(midi)

        if parts:
            notes_to_parse = parts.parts[0].recurse()
        else:
            notes_to_parse = midi.flat.notes

        for element in notes_to_parse:

            if isinstance(element, note.Note):
                notes.append(str(element.pitch))

            elif isinstance(element, chord.Chord):
                notes.append('.'.join(str(n) for n in element.normalOrder))

        print(f"Success: {file}")

    except Exception as e:
        print(f"Error in {file}")
        print(e)

with open("notes.pkl", "wb") as f:
    pickle.dump(notes, f)

print(f"\nTotal Notes Extracted: {len(notes)}")
print("notes.pkl created successfully!")

