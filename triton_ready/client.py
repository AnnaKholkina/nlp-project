import tritonclient.http as httpclient
import numpy as np

value = ["Теннисист Александр Бублик стал первой ракеткой мира.", "Министерство экономики РФ приняли поправки в налоговый кодекс."]
batch_size = len(value)

client = httpclient.InferenceServerClient("localhost:8000")


value = np.array([v.encode("utf-8") for v in value], dtype=np.object_)
value = value.reshape([1, batch_size])

inputs = [httpclient.InferInput("TEXT", value.shape, "BYTES")]
inputs[0].set_data_from_numpy(value)

outputs = [httpclient.InferRequestedOutput("LOGITS")]

response = client.infer("topic_pipeline", inputs=inputs, outputs=outputs)
logits = response.as_numpy("LOGITS")
predictions = np.argmax(logits, axis=1)
print("Predicted class indices:", predictions)
