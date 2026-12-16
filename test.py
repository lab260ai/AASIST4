from transformers import Wav2Vec2Model

model = Wav2Vec2Model.from_pretrained("ylacombe/omniASR_W2V_1B_SSL")

print(model)
