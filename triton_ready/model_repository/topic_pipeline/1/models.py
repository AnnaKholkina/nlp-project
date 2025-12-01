import numpy as np
import triton_python_backend_utils as pb_utils


class TopicModel(object):
    def __init__(
        self,
        model_name: str = "topic_model",
        model_version: str = "",
    ):
        """
        Initialize the TopicModel.

        Parameters
        ----------
        model_name : str
            Name of the model to use for inference.
        model_version : str, optional
            Version of the model to use. Default is an empty string, which means the latest version.
        """
        self.model_name = model_name
        self.model_version = model_version
        self.logger = pb_utils.Logger
        self._reset()

    def _reset(self, bs: int = 1) -> None:
        """
        Reset the model state, primarily used for resetting batch size.

        Parameters
        ----------
        bs : int, optional
            Batch size to reset to. Default is 1.
        """
        self._last_bs = bs

    def __call__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
    ) -> np.ndarray:
        # Validate input data types
        assert input_ids.dtype == np.int64, "input_ids must be of dtype np.int64"
        assert (
            attention_mask.dtype == np.int64
        ), "attention_mask must be of dtype np.int64"

        # Input
        input_ids_tensor = pb_utils.Tensor(
            "input_ids", np.array(input_ids, dtype=np.int64)
        )
        attention_mask_tensor = pb_utils.Tensor(
            "attention_mask", np.array(attention_mask, dtype=np.int64)
        )

        inference_request = pb_utils.InferenceRequest(
            model_name=self.model_name,
            requested_output_names=["output"],
            inputs=[
                input_ids_tensor,
                attention_mask_tensor,
            ],
        )
        response = inference_request.exec()

        response_logits = pb_utils.get_output_tensor_by_name(response, "output")
        # Check if the inference response has an error
        if response.has_error():
            raise pb_utils.TritonModelException(response.error().message())
        else:
            y = response_logits.as_numpy()

            return y
