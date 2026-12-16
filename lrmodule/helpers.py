import logging

import numpy as np
from lir import InstanceData, Transformer
from lir.aggregation import Aggregation, AggregationData
from lir.util import check_type

LOG = logging.getLogger(__name__)


def transform_marktype_ccf(original_score):
    """Transform the 'ccf' score using a log transformation.

    The input values are expected to be in the range [-1, 1]. They are first scaled to [0, 1], after which a logit
    transformation is applied. The scaled values are clipped to [1e-9, 1 - 1e-9] to avoid infinite transformed scores
    for input values of exactly -1 or 1.
    """
    transformed_score = (original_score + 1) / 2
    transformed_score = np.clip(transformed_score, 1e-9, 1 - 1e-9)
    transformed_score = np.log10(transformed_score / (1 - transformed_score))
    return transformed_score.reshape(-1, 1)


def transform_marktype_accf(original_score):
    """Transform the 'accf' score using a log transformation.

    The input values are expected to be in the range [-100, 100]. They are first scaled to [0, 1], after which a logit
    transformation is applied. The scaled values are clipped to [1e-9, 1 - 1e-9] to avoid infinite transformed scores
    for input values of exactly -100 or 100.
    """
    transformed_score = original_score / 100
    transformed_score = (transformed_score + 1) / 2
    transformed_score = np.clip(transformed_score, 1e-9, 1 - 1e-9)
    transformed_score = np.log10(transformed_score / (1 - transformed_score))
    return transformed_score.reshape(-1, 1)


def transform_marktype_rel_cmc(original_score: np.ndarray) -> np.ndarray:
    """Transform the 'rel_cmc' score by calculating the ratio between the two columns.

    Currently not used, but equivalent to the Matlab implementation.
    """
    cmc = original_score[:, 0]
    n = original_score[:, 1]
    return cmc / n


def transform_marktype_cmc_minus_one(original_score: np.ndarray) -> np.ndarray:
    """Transform the two CMC variables by subtracting 1.

    For some traces, it was observed that 0 CMC's was never present in the data; this does not match with a binomial
    model. As a first attempt to make the data more binomial-like, we subtract 1 from both CMC and N.
    """
    transformed_score = original_score - 1
    if (transformed_score < 0).any():
        transformed_score[transformed_score < 0] = 0
        raise Warning("Negative count obtained after transformation: set to 0.")
    return transformed_score


class FullFitLRSystem(Aggregation):
    def report(self, data: AggregationData) -> None:
        """Fit the LR-system on all available data."""
        if data.get_full_fit_lrsystem is not None:
            data.get_full_fit_lrsystem()
        else:
            LOG.warning(f"No full-data-fitted model factory available for run `{data.run_name}`.")


class CombineMaterials(Transformer):
    """Combine the materials of both instances in a pair into a single category.

    The materials are sorted before they are joined, so that a comparison of, for example, a brass casing with a
    nickel casing results in the same ``MaterialCombination`` regardless of which casing is ``Material1``. This
    keeps the number of categories limited to the actual material combinations (e.g. ``Brass-Brass``,
    ``Brass-Nickel`` and ``Nickel-Nickel``) instead of all ordered pairs.
    """

    def apply[DataType: InstanceData](self, instances: DataType) -> DataType:
        """
        Add a ``MaterialCombination`` field based on ``Material1`` and ``Material2``.

        Parameters
        ----------
        instances : InstanceData
            The dataset to transform. Must have ``Material1`` and ``Material2`` fields, which can be added with the
            ``extra_fields`` option of the CSV data provider.

        Returns
        -------
        InstanceData
            A copy of the dataset with an additional ``MaterialCombination`` field.
        """
        material1 = check_type(np.ndarray, getattr(instances, "Material1", None), "`Material1` is required")
        material2 = check_type(np.ndarray, getattr(instances, "Material2", None), "`Material2` is required")

        if material1.shape != material2.shape:
            raise ValueError(
                f"`Material1` and `Material2` must have the same shape: {material1.shape} != {material2.shape}"
            )

        combinations = np.sort(np.column_stack((material1.astype(str), material2.astype(str))), axis=1)
        material_combination = combinations[:, 0] + "-" + combinations[:, 1]

        return instances.replace(MaterialCombination=material_combination)
