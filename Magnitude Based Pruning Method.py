import numpy as np

def magnitude_prune_model(model, pruning_percentage=0.2):
    """Applies magnitude-based pruning to a Keras model."""
    pruned_model = keras.models.clone_model(model)
    pruned_model.set_weights(model.get_weights())

    print(f"Applying magnitude-based pruning with a pruning percentage of {pruning_percentage*100}%...")

    total_weights = 0
    all_weights_flat = []

    for layer in pruned_model.layers:
        if isinstance(layer, layers.Dense) and layer.trainable_weights:
            weights = layer.get_weights()[0] # Get kernel weights
            total_weights += weights.size
            all_weights_flat.extend(np.abs(weights).flatten())

    # Determine the pruning threshold
    if not all_weights_flat:
        print("No trainable weights found for pruning.")
        return pruned_model

    all_weights_flat.sort() # Sort by magnitude to find the threshold
    threshold_index = int(len(all_weights_flat) * pruning_percentage)
    pruning_threshold = all_weights_flat[threshold_index]

    pruned_count = 0
    for layer in pruned_model.layers:
        if isinstance(layer, layers.Dense) and layer.trainable_weights:
            weights = layer.get_weights()[0] # Kernel weights
            biases = layer.get_weights()[1] if len(layer.get_weights()) > 1 else None

            # Apply pruning: set weights below threshold to zero
            pruned_weights = np.where(np.abs(weights) < pruning_threshold, 0., weights)
            pruned_count += np.sum(pruned_weights == 0)

            # Set the new weights for the layer
            if biases is not None:
                layer.set_weights([pruned_weights, biases])
            else:
                layer.set_weights([pruned_weights])

    print(f"Original total trainable weights: {total_weights}")
    print(f"Number of pruned weights (set to 0): {pruned_count}")
    print(f"Pruning completed. {pruned_count / total_weights * 100:.2f}% of weights pruned.")

    # Re-compile the pruned model to reflect changes in trainable parameters (if any, although Keras doesn't 'remove' them)
    pruned_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return pruned_model

if 'model' in locals():
    # Apply pruning with a 20% pruning percentage as an example
    pruned_model = magnitude_prune_model(model, pruning_percentage=0.2)
    print("\nPruned Model Summary:")
    pruned_model.summary()
else:
    print("Original model not found. Please ensure the model is trained before pruning.")