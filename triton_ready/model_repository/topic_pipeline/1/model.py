import triton_python_backend_utils as pb_utils
from .models import TopicModel
from transformers import AutoTokenizer
import numpy as np


class TritonPythonModel:
    def initialize(self, args):
        """
        Инициализация модели Triton Python backend.
        Загружаем TopicModel и токенизатор.
        """

        self.model = TopicModel()

        self.tokenizer = AutoTokenizer.from_pretrained(
            "/models/topic_pipeline/1/tokenizer/", local_files_only=True
        )
        
        self.class_mapping = {
            0: "unknown",
            1: "domestic_conversations",
            2: "science",
            3: "conflicts",
            4: "economics",
            5: "health",
            6: "culture",
            7: "travel",
            8: "business",
            9: "politics",
            10: "ecology",
            11: "sport",
            12: "climate",
        }

    def execute(self, requests):
        """
        Обработка batch запросов.
        """
        responses = []

        for request in requests:
            input_tensor = pb_utils.get_input_tensor_by_name(
                request, "TEXT"
            ).as_numpy()[0]

            texts = [text.decode("utf-8") for text in input_tensor]

            enc = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                return_tensors="np"
            )

            input_ids = enc["input_ids"].astype(np.int64)
            attention_mask = enc["attention_mask"].astype(np.int64)

            logits = self.model(input_ids=input_ids, attention_mask=attention_mask)

            output_tensor = pb_utils.Tensor("LOGITS", logits.astype(np.float32))
            response = pb_utils.InferenceResponse(output_tensors=[output_tensor])
            responses.append(response)

        return responses
