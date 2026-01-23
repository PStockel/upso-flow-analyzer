
import numpy as np


def gram_schmidt_feature_selection(features, flow_values, n_components, phase_name=""):
    """
    Select features using Gram-Schmidt orthogonalization based on correlation with flow.
    
    Algorithm:
    1. Calculate correlations of all features with flow values
    2. Select feature with highest absolute correlation
    3. Normalize the selected feature (L2 normalization)
    4. Orthogonalize all remaining features against the selected one
    5. Zero out the selected feature to prevent re-selection
    6. Repeat until N components selected
    
    Args:
        features: Input features (n_samples, n_features)
        flow_values: Flow values to correlate with (n_samples,)
        n_components: Number of components to select
        phase_name: Name of the phase for logging
    
    Returns:
        reduced_features: Orthogonalized feature matrix (n_samples, n_components)
        transformation_data: Dict containing indices, normalization_factors, orthogonal_basis, 
        and correlations
    """
    features_work = features.copy().astype(np.float64)
    n_samples, n_features = features_work.shape
    
    selected_features = np.zeros((n_samples, n_components))
    selected_indices = []
    correlations = []
    normalization_factors = []
    orthogonal_basis = []
    
    for step in range(n_components):
        # Step 2: Calculate correlations with orthogonalized features
        step_correlations = []
        for i in range(n_features):
            if i in selected_indices:
                # Skip already selected features
                step_correlations.append((i, -1.0, 0.0))
                continue
                
            feature_col = features_work[:, i]
            std_val = np.std(feature_col)
            if std_val > 1e-10:
                corr = np.corrcoef(feature_col, flow_values)[0, 1]
                step_correlations.append((i, abs(corr), corr))
            else:
                step_correlations.append((i, 0.0, 0.0))
        
        # Select feature with highest absolute correlation
        step_correlations.sort(key=lambda x: x[1], reverse=True)
        selected_idx, abs_corr, signed_corr = step_correlations[0]
        
        # Extract and normalize the selected feature (L2 normalization)
        selected_vector = features_work[:, selected_idx].copy()
        norm = np.linalg.norm(selected_vector)
        
        if norm > 1e-10:
            normalized_vector = selected_vector / norm
        else:
            normalized_vector = selected_vector
            norm = 1.0
        
        # Store results
        selected_features[:, step] = normalized_vector
        selected_indices.append(selected_idx)
        correlations.append(abs_corr)
        normalization_factors.append(norm)
        orthogonal_basis.append(normalized_vector)
        
        # Orthogonalize remaining features against selected one
        for i in range(n_features):
            if i != selected_idx:
                projection = np.dot(features_work[:, i], normalized_vector)
                features_work[:, i] -= projection * normalized_vector
        
        # Zero out selected feature to prevent re-selection
        features_work[:, selected_idx] = 0.0
    
    transformation_data = {
        'selected_indices': selected_indices,
        'normalization_factors': normalization_factors,
        'orthogonal_basis': orthogonal_basis,
        'correlations': correlations
    }
    
    return selected_features, transformation_data


def apply_gram_schmidt_transformation(features, transformation_data, phase_name=""):
    """
    Apply Gram-Schmidt transformation to new data using training-derived parameters.
    
    This applies the same normalization and orthogonalization sequence as training,
    using the training-derived feature indices and normalization factors.
    
    Args:
        features: Input features (n_samples, n_features)
        transformation_data: Dict with selected_indices, normalization_factors from training
        phase_name: Name of the phase for logging
    
    Returns:
        transformed_features: Transformed feature matrix (n_samples, n_components)
    """
    selected_indices = transformation_data['selected_indices']
    normalization_factors = transformation_data['normalization_factors']
    
    n_samples = features.shape[0]
    n_components = len(selected_indices)
    transformed_features = np.zeros((n_samples, n_components))
    features_work = features.copy().astype(np.float64)
    
    for step in range(n_components):
        idx = selected_indices[step]
        norm = normalization_factors[step]
        
        # Extract selected feature
        selected_vector = features_work[:, idx].copy()
        
        # Calculate actual norm of test data vector
        actual_norm = np.linalg.norm(selected_vector)
        
        # Normalize using actual norm if it's significant, otherwise use a fallback
        if actual_norm > 1e-10:
            normalized_vector = selected_vector / actual_norm
        elif norm > 1e-10:
            # Fallback to training norm if actual norm is too small
            normalized_vector = selected_vector / norm
        else:
            # If both norms are too small, just use the vector as-is
            normalized_vector = selected_vector

        # Check for NaN or Inf values
        if np.any(np.isnan(normalized_vector)) or np.any(np.isinf(normalized_vector)):
            # Replace with zeros if we have numerical issues
            normalized_vector = np.zeros_like(normalized_vector)
        
        transformed_features[:, step] = normalized_vector
        
        # Orthogonalize remaining features against the current normalized vector
        # Only if normalized_vector has significant magnitude
        if np.linalg.norm(normalized_vector) > 1e-10:
            for i in range(features.shape[1]):
                if i != idx:
                    projection = np.dot(features_work[:, i], normalized_vector)
                    if not np.isnan(projection) and not np.isinf(projection):
                        features_work[:, i] -= projection * normalized_vector
        
        features_work[:, idx] = 0.0
    
    # Final check: replace any NaN or Inf with zeros
    transformed_features = np.nan_to_num(transformed_features, nan=0.0, posinf=0.0, neginf=0.0)
    
    return transformed_features