import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

def sensitivity_prune_model(model, X_sample, y_sample, pruning_percentage=0.2):
    """Prunes weights based on gradient sensitivity (dLoss/dWeight)."""
    # 1. Calculate Gradients
    with tf.GradientTape() as tape:
        predictions = model(X_sample.values if hasattr(X_sample, 'values') else X_sample)
        loss = tf.keras.losses.MSE(y_sample, predictions)
    
    grads = tape.gradient(loss, model.trainable_variables)
    
    # 2. Collect sensitivities (absolute gradient values)
    all_sensitivities = []
    for grad in grads:
        if grad is not None:
            all_sensitivities.extend(np.abs(grad.numpy()).flatten())
    
    # 3. Determine threshold
    threshold = np.percentile(all_sensitivities, pruning_percentage * 100)
    
    # 4. Apply Pruning
    pruned_model = tf.keras.models.clone_model(model)
    pruned_model.set_weights(model.get_weights())
    
    weights = pruned_model.get_weights()
    new_weights = []
    
    # We need to map gradients back to weights. Gradient indices match with model.trainable_variables
    grad_idx = 0
    for i in range(len(weights)):
        # Check if this weight set corresponds to a kernel (usually has rank 2)
        if len(weights[i].shape) == 2:
            mask = np.abs(grads[grad_idx].numpy()) >= threshold
            new_weights.append(weights[i] * mask)
            grad_idx += 1
        else:
            # Bias or non-kernel weights
            new_weights.append(weights[i])
            if len(weights[i].shape) > 0: # If it was a trainable bias
                 grad_idx += 1

    pruned_model.set_weights(new_weights)
    pruned_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    print(f"\n--- Evaluating at {pruning_percentage*100}% sparsity ---")
    return pruned_model



if 'model' in locals() and 'X_test' in locals() and 'y_test' in locals():
    pruning_percentages = np.arange(0, 1.0, 0.1)
    sensitivity_results = []
    
    # Use a small sample for gradient calculation to keep it efficient
    sample_X = X_train.iloc[:500]
    sample_y = y_train.iloc[:500]

    print("Evaluating sensitivity-based pruning levels...")
    for p_percent in pruning_percentages:
        s_pruned_model = sensitivity_prune_model(model, sample_X, sample_y, pruning_percentage=p_percent)
        loss, mae = s_pruned_model.evaluate(X_test, y_test, verbose=0)
        sensitivity_results.append((p_percent * 100, loss))
        print(f"Sparsity {p_percent*100:.0f}% | Test Loss: {loss:.4f}")

    # Visualization
    sparsity_levels, losses = zip(*sensitivity_results)
    plt.figure(figsize=(10, 6))
    plt.plot(sparsity_levels, losses, marker='s', color='orange', label='Sensitivity-Based')
    
    # If results from previous magnitude pruning exist, plot them for comparison
    if 'pruning_levels' in locals() and 'test_losses' in locals():
        plt.plot(pruning_levels, test_losses, marker='o', color='blue', label='Magnitude-Based')

    plt.title('Test Loss (MSE) vs. Sparsity Level')
    plt.xlabel('Sparsity (%)')
    plt.ylabel('Test Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.show()

