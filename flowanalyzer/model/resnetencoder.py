"""Encoder for ResNet models."""

import os
from pickle import UnpicklingError

import numpy as np
import torch
import torchvision as tv

from flowanalyzer.data.sensordata.bscan import BScan, get_bscan_tensor
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.features.feature import Feature, get_selected_features_per_phase
from flowanalyzer.model.baseencoder import BaseEncoder
from flowanalyzer.utils.arrayutils import norm_from_min_to_max
from flowanalyzer.utils.filenames import Filenames


class ResNetEncoder(BaseEncoder):
    """Encoder for ResNet Encoder models."""

    def __init__(self, id: str, model_type: str = "ResNet"):
        """
        Initializes the ResNetEncoder with a ResNet model.

        Args:
            id (str): Unique identifier for the model.
            model_type (str): Type of the model, should be "ResNet".
        """
        if model_type.lower() != "resnet":
            raise ValueError(
                f"Model type {model_type} is not supported for ResNetEncoder. Only for 'ResNet'."
            )

        super().__init__(id=id, model_type=model_type)

        param_dict = np.load(
            os.path.join(self.dir, Filenames.model_parameters), allow_pickle=True
        ).item()
        self.normalization_max = param_dict[
            "max_val"
        ]  # TODO: rename to normalization_max in param_dict
        self.normalization_min = param_dict["min_val"]
        self.normalization_mean = param_dict["mean_val"]
        self.transforms = tv.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

        self.measurement_selection = dict(
            zip(param_dict["assignment_description"], param_dict["measurement_assignment"])
        )

        feature_list = [Feature(name, idx) for name, idx in self.measurement_selection.items()]

        self.selected_features_per_phase = get_selected_features_per_phase(
            feature_dict=param_dict["reduction_idx"], feature_list=feature_list
        )  # TODO: rename to selected_features_per_phase in param_dict

    def _initialize_encoder(self):
        resnet = tv.models.resnet50(weights=None)
        self.encoder = torch.nn.Sequential(*(list(resnet.children())[:-1]))
        try:
            self.encoder.load_state_dict(
                torch.load(os.path.join(self.dir, Filenames.encoder_weights), weights_only=True)
            )
        except UnpicklingError:
            # for cpu only machines
            self.encoder.load_state_dict(
                torch.load(
                    os.path.join(self.dir, Filenames.encoder_weights),
                    weights_only=True,
                    map_location=torch.device("cpu"),
                )
            )
        self.encoder.eval()
        self.encoder.to(self.device)

    def encode_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Encodes a list of BScans into a list of embeddings using the ResNet model.

        Args:
            bscans (list[BScan]): List of BScan objects to encode.

        Returns:
            List[Embedding]: List of encoded embeddings.
        """

        bscan_tensors = get_bscan_tensor(bscans).float().to(self.device)
        bscan_timestamps = [bscan.timestamp for bscan in bscans]

        embeddings = []
        for measurement_idx in range(bscan_tensors.shape[1]):
            indexed_bscan_tensors = self.transforms(
                bscan_tensors[:, measurement_idx, :, :, :].to(self.device)
            )

            indexed_embeddings = self.encoder(indexed_bscan_tensors)
            indexed_embeddings = indexed_embeddings.view(
                indexed_embeddings.shape[0], 1, indexed_embeddings.shape[1]
            )

            embeddings.append(indexed_embeddings.cpu().detach().numpy())

        embeddings = np.concatenate(embeddings, axis=1)

        embeddings = [
            Embedding(embeddings[bscan_idx], bscan_timestamps[bscan_idx])
            for bscan_idx in range(len(bscans))
        ]

        return embeddings

    def normalize_bscans(self, bscans):
        """
        Normalizes a list of BScans.

        Dimensions of the (intermediate) BScan data:
            - bscans.scan_data: (a, b, c, d)
                - a: Selected measurements
                - b: Representations (abs, real, img)
                - c: Ascan number
                - d: Ascan values
            - bscan_array: (a, b, c, d, e)
                - a: Sampled BScans
                - b: Selected measurements
                - c: Representations (abs, real, img)
                - d: Ascan number
                - e: Ascan values
            - preprocessed_bscan_array: (a, b, c, d, e)
                - a: Sampled BScans
                - b: Selected measurements
                - c: Representations (abs, real, img)
                - d: Ascan number
                - e: Ascan values

        Args:
            bscans (list[BScan]): List of BScan objects to normalize.

        Returns:
            List[BScan]: List of normalized BScans.
        """

        bscan_array = np.array([bscan.scan_data for bscan in bscans])
        bscan_timestamps = [bscan.timestamp for bscan in bscans]
        preprocessed_bscan_array = np.zeros_like(bscan_array)

        for selection_entry_idx, (measurement_name, measurement_idx) in enumerate(
            self.measurement_selection.items()
        ):
            indexed_bscan_array = bscan_array[:, selection_entry_idx, :, :]

            cur_maxs = self.normalization_max[selection_entry_idx].reshape((1, 1, -1))
            # cur_mins = self.normalization_min[selection_entry_idx].reshape((1,1,-1))
            cur_means = self.normalization_mean[selection_entry_idx].reshape((1, 1, -1))

            if isinstance(measurement_idx, list):
                for representation_idx in range(indexed_bscan_array.shape[1]):
                    if representation_idx == 2:
                        preprocessed_bscan_array[
                            :, selection_entry_idx, representation_idx, :, :
                        ] = norm_from_min_to_max(
                            indexed_bscan_array[:, representation_idx, :, :],
                            min_val=0,
                            max_val=cur_maxs,
                        )
                    else:
                        preprocessed_bscan_array[
                            :, selection_entry_idx, representation_idx, :, :
                        ] = indexed_bscan_array[:, representation_idx, :, :]
            elif measurement_name.startswith("doppler"):
                for representation_idx in range(indexed_bscan_array.shape[1]):
                    if representation_idx == 0:
                        preprocessed_bscan_array[
                            :, selection_entry_idx, representation_idx, :, :
                        ] = norm_from_min_to_max(
                            indexed_bscan_array[:, representation_idx, :, :],
                            min_val=0,
                            max_val=cur_maxs,
                        )
                    else:
                        preprocessed_bscan_array[
                            :, selection_entry_idx, representation_idx, :, :
                        ] = norm_from_min_to_max(
                            indexed_bscan_array[:, representation_idx, :, :],
                            min_val=-cur_maxs,
                            max_val=cur_maxs,
                        )

            else:
                for representation_idx in range(indexed_bscan_array.shape[1]):
                    preprocessed_bscan_array[:, selection_entry_idx, representation_idx, :, :] = (
                        norm_from_min_to_max(
                            indexed_bscan_array[:, representation_idx, :, :] - cur_means,
                            min_val=-cur_maxs,
                            max_val=cur_maxs,
                        )
                    )

        normalized_bscans = [
            BScan(
                bscan_timestamps[bscan_idx],
                preprocessed_bscan_array[bscan_idx],
                bscans[bscan_idx].ascan_sampling_time,
                bscans[bscan_idx].measurement_descriptions,
            )
            for bscan_idx in range(len(bscans))
        ]

        return normalized_bscans

    def preprocess_bscans(self, bscans: list[BScan]) -> list[BScan]:
        """
        Preprocesses a list of BScans.
        Select measurements, calculate representations (abs, real, img) and
        evaluate doppler values of measurement if applicable.

        Dimensions of the (intermediate) BScan data:
            - bscans.scan_data: (a, b, c)
                - a: Measurements
                - b: Ascan number
                - c: Ascan values
            - bscan_array: (e, a, b, c)
                - a: Sampled BScans
                - b: Measurements
                - c: Ascan number
                - d: Ascan values
            - preprocessed_bscan_array: (e, f, g, c, d)
                - a: Sampled BScans
                - b: Measurements
                - c: Representations (abs, real or img)
                - d: Ascan number
                - e: Ascan values
            - preprocessed_bscans: list of BScan objects (i)
                - preprocessed_bscans.scan_data: (a, b, c, d)
                    - a: Selected measurements
                    - b: Representations (abs, real or img)
                    - c: Ascan number
                    - d: Ascan values

        Args:
            bscans (list[BScan]): List of BScan objects to preprocess.

        Returns:
            List[BScan]: List of preprocessed BScans.
        """
        # TODO: merge this with sampling? because measurements are selected in this

        bscan_array = np.array([bscan.scan_data for bscan in bscans])
        bscan_timestamps = [bscan.timestamp for bscan in bscans]

        preprocessed_bscan_array = np.zeros(
            (
                # number of sampled bscans
                bscan_array.shape[0],
                # number of selected measurements
                len(self.measurement_selection),
                # representations (abs, real or img)
                3,
                # ascan number
                bscan_array.shape[2],
                # ascan values
                bscan_array.shape[3],
            ),
            dtype=np.float32,
        )

        for selection_entry_idx, (measurement_name, measurement_idx) in enumerate(
            self.measurement_selection.items()
        ):
            cur_bscan_array = bscan_array[:, measurement_idx, :, :]
            if isinstance(measurement_idx, list):
                # if measurement_idx is a list, cur_bscan_array contains multiple measurements
                # the values are calculated over all selected measurements
                preprocessed_bscan_array[:, selection_entry_idx, 0, :, :] = np.mean(
                    np.diff(np.angle(cur_bscan_array), axis=1), axis=1
                )
                preprocessed_bscan_array[:, selection_entry_idx, 1, :, :] = np.squeeze(
                    evaluate_doppler(cur_bscan_array)
                )
                preprocessed_bscan_array[:, selection_entry_idx, 2, :, :] = np.squeeze(
                    np.abs(np.mean(cur_bscan_array, axis=1))
                )
            elif measurement_name.startswith("doppler"):
                preprocessed_bscan_array[:, selection_entry_idx, 0, :, :] = np.squeeze(
                    np.abs(cur_bscan_array)
                )
                preprocessed_bscan_array[:, selection_entry_idx, 1, :, :] = np.squeeze(
                    np.real(cur_bscan_array)
                )
                preprocessed_bscan_array[:, selection_entry_idx, 2, :, :] = np.squeeze(
                    np.imag(cur_bscan_array)
                )
            else:
                preprocessed_bscan_array[:, selection_entry_idx, 0, :, :] = np.squeeze(
                    np.abs(cur_bscan_array)
                )
                preprocessed_bscan_array[:, selection_entry_idx, 1, :, :] = np.squeeze(
                    np.abs(cur_bscan_array)
                )
                preprocessed_bscan_array[:, selection_entry_idx, 2, :, :] = np.squeeze(
                    np.abs(cur_bscan_array)
                )

        preprocessed_bscans = [
            BScan(
                timestamp=bscan_timestamps[bscan_idx],
                scan_data=preprocessed_bscan_array[bscan_idx],
                ascan_sampling_time=bscans[bscan_idx].ascan_sampling_time,
                measurement_descriptions=list(self.measurement_selection.keys()),
            )
            for bscan_idx in range(len(bscans))
        ]
        return preprocessed_bscans

    def postprocess_embeddings(self, embeddings: list[Embedding]) -> list[Embedding]:
        """
        Postprocesses a list of embeddings.

        Args:
            embeddings (list[Embedding]): List of embeddings to postprocess.

        Returns:
            List[Embedding]: List of postprocessed embeddings.
        """

        processed_embeddings = self.reduce_embedding(embeddings)
        return processed_embeddings

    def reduce_embedding(self, embeddings: list[Embedding]) -> list[Embedding]:
        """
        Reduces the embedding dimensions to the selected embeddings defined in
        selected_features_per_phase.

        Dimensions of the (intermediate) Embedding data:
            - embeddings.embedding: (a, b)
                - a: Selected measurements
                - b: Embedding dimension (2048)

            - embedding_array: (a, b, c)
                - a: Number of sampled BScans/embeddings
                - b: Selected measurements
                - c: Embedding dimension (2048)

            - reduced_embedding_dict: dict[str, np.ndarray]
                - key: phase name
                - value: list of FeatureSelection object containing the selected features for
                that phase

        Args:
            embeddings: list[Embedding]: List of embeddings to reduce.

        Returns:
            list[Embedding]: List of reduced embeddings.
        """
        embedding_array = np.array([embedding.embedding for embedding in embeddings])
        embedding_timestamps = [embedding.timestamp for embedding in embeddings]
        reduced_embedding_dict = {}
        for phase, phase_features in self.selected_features_per_phase.items():
            reduced_embedding_dict[phase] = []

            for measurement_idx, feature in enumerate(phase_features):
                reduced_embedding_dict[phase].append(
                    embedding_array[:, measurement_idx, feature.selected_features]
                )

            reduced_embedding_dict[phase] = np.concatenate(reduced_embedding_dict[phase], axis=1)
        embeddings_stacked = np.stack(list(reduced_embedding_dict.values()), axis=1)

        reduced_embeddings = [
            Embedding(embeddings_stacked[embedding_idx], embedding_timestamps[embedding_idx])
            for embedding_idx in range(len(embeddings))
        ]

        return reduced_embeddings


def evaluate_doppler(doppler_data: np.ndarray) -> np.ndarray:
    """
    Evaluate the doppler data to get the speed of the liquid.
    The Amplitude of doppler data is normalized on dc_value, and the correlation of the phases is
    calculated in periods of 2*pi.

    Args:
        doppler_data (np.ndarray): Doppler data with shape
            (number of sampled bscans, ascan number, ascan values)

    Returns:
        np.ndarray: Average phase difference across the ascans, normalized to 2*pi.
    """

    eps = 1e-8
    dc_value = np.mean(doppler_data, axis=1, keepdims=True)
    iq_a_scan_complex = doppler_data - dc_value

    # find phase
    corr = iq_a_scan_complex[:, 0:-1, :] * np.conj(iq_a_scan_complex[:, 1::, :])
    phase = np.angle(corr) / (2.0 * np.pi)  # in periods
    amplitude = np.abs(corr) + eps

    phase_scaled = np.average(phase, weights=amplitude, axis=1, keepdims=True)

    return phase_scaled
