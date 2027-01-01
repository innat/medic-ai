# Losses

Loss functions exported by `medicai.losses`.


## Dice

```{eval-rst}
.. autoclass:: medicai.losses.BinaryDiceLoss

.. autoclass:: medicai.losses.CategoricalDiceLoss

.. autoclass:: medicai.losses.SparseDiceLoss
```

## Dice Cross-Entropy

For a model with a linear segmentation head, use `from_logits=True`.
The Dice term uses softmax probabilities for categorical targets or sigmoid
probabilities for binary targets; CE or BCE uses the logits directly.
Select `from_logits=False` if the model already outputs probabilities.

```{eval-rst}
.. autoclass:: medicai.losses.BinaryDiceCELoss

.. autoclass:: medicai.losses.CategoricalDiceCELoss

.. autoclass:: medicai.losses.SparseDiceCELoss
```

## Generalized Dice

```{eval-rst}
.. autoclass:: medicai.losses.BinaryGeneralizedDiceLoss

.. autoclass:: medicai.losses.CategoricalGeneralizedDiceLoss

.. autoclass:: medicai.losses.SparseGeneralizedDiceLoss
```

## IoU

```{eval-rst}
.. autoclass:: medicai.losses.BinaryIoULoss

.. autoclass:: medicai.losses.CategoricalIoULoss

.. autoclass:: medicai.losses.SparseIoULoss
```

## Tversky

```{eval-rst}
.. autoclass:: medicai.losses.BinaryTverskyLoss

.. autoclass:: medicai.losses.CategoricalTverskyLoss

.. autoclass:: medicai.losses.SparseTverskyLoss
```

## Centerline Dice

```{eval-rst}
.. autoclass:: medicai.losses.BinaryCenterlineDiceLoss

.. autoclass:: medicai.losses.CategoricalCenterlineDiceLoss

.. autoclass:: medicai.losses.SparseCenterlineDiceLoss
```
