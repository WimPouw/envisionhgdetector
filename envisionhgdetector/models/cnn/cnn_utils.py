"""The CNN architecture, shared by training and inference."""

import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model
from envisionhgdetector.config_schema import CNNModelConfig

class BasicPreprocessing(layers.Layer):
    """
    Basic preprocessing - adds noise during training.
    """
    def __init__(self, noise_stddev: float, **kwargs):
        super().__init__(**kwargs)
        self.noise_stddev = noise_stddev
        
    def call(self, inputs, training=None):
        if training:
            noise = tf.random.normal(
                shape=tf.shape(inputs),
                mean=0.0,
                stddev=self.noise_stddev,
                dtype=tf.float32
            )
            inputs = inputs + noise
        return inputs

    def get_config(self):
        """Needed to save the whole model."""
        return {**super().get_config(), "noise_stddev": self.noise_stddev}

class EnhancedPreprocessing(layers.Layer):
    """
    Enhanced preprocessing with derivatives and augmentation.

    Centers each window, adds the first and second differences between frames (three times
    as many features) and normalizes every frame. Noise, scaling and frame drop are only
    applied during training. No model has been trained with it yet.
    """
    # Fixed, not part of the config
    SCALE_RANGE = (0.995, 1.005)
    FRAME_DROP_PROBABILITY = 0.01

    def __init__(self, noise_stddev: float, **kwargs):
        super().__init__(**kwargs)
        self.noise_stddev = noise_stddev

    def call(self, inputs, training=None):
        x = inputs
        
        # Center features
        x = x - tf.reduce_mean(x, axis=-2, keepdims=True)
        
        # Compute derivatives
        t_deriv = x[:, 1:] - x[:, :-1]
        t_deriv = tf.pad(t_deriv, [[0, 0], [1, 0], [0, 0]])
        
        t_deriv_2 = t_deriv[:, 1:] - t_deriv[:, :-1]
        t_deriv_2 = tf.pad(t_deriv_2, [[0, 0], [1, 0], [0, 0]])
        
        # Concatenate features with derivatives
        x = tf.concat([x, t_deriv, t_deriv_2], axis=-1)
        
        if training:
            # Add noise
            x = x + tf.random.normal(tf.shape(x), stddev=self.noise_stddev)
            
            # Random scaling
            scale = tf.random.uniform([], self.SCALE_RANGE[0], self.SCALE_RANGE[1])
            x = x * scale
            
            # Random frame drop
            mask = tf.cast(tf.random.uniform(tf.shape(x)[:2]) > self.FRAME_DROP_PROBABILITY, x.dtype)
            x = x * mask[:, :, tf.newaxis]
        
        # Normalize
        mean = tf.reduce_mean(x, axis=-1, keepdims=True)
        std = tf.math.reduce_std(x, axis=-1, keepdims=True) + 1e-8
        x = (x - mean) / std
        
        return x

    def get_config(self):
        """Needed to save the whole model."""
        return {**super().get_config(), "noise_stddev": self.noise_stddev}

PREPROCESSING_LAYERS = {"basic": BasicPreprocessing, "enhanced": EnhancedPreprocessing}

def build_cnn(window_length: int, n_features: int, config: CNNModelConfig) -> Model:
    """
    Create the gesture detection CNN with residual blocks, without trained weights.
    
    - Residual convolutional blocks with skip connections
    - Global average + max pooling
    - Binary sigmoid output (0: NoGesture, 1: Gesture)
    
    Args:
        window_length: Number of frames per window.
        n_features: Number of features per frame.
        config: The model section of the config file.
    
    Returns:
        Keras Model, not compiled
    """
    inputs = layers.Input(shape=(window_length, n_features), name="input")
    x = PREPROCESSING_LAYERS[config.preprocessing](config.noise_stddev)(inputs)
    
    # ========================================================================
    # RESIDUAL CONVOLUTIONAL BLOCKS
    # ========================================================================
    for i, filters in enumerate(config.conv_filters):
        shortcut = x
        
        # Main path
        x = layers.Conv1D(
            filters,
            config.conv_kernel_size,
            padding="same",
            kernel_regularizer=regularizers.l2(config.l2_weight)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        
        # Spatial dropout for regularization
        x = layers.SpatialDropout1D(config.spatial_dropout_rate)(x)
        
        # Downsample via pooling
        x = layers.MaxPooling1D(pool_size=config.pool_size, strides=2, padding='same')(x)
        
        # Shortcut path (1x1 conv to match dimensions)
        shortcut = layers.Conv1D(
            filters, 
            1, 
            strides=2, 
            padding="same",
            kernel_regularizer=regularizers.l2(config.l2_weight)
        )(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
        
        # Merge
        x = layers.Add()([x, shortcut])
        x = layers.Activation("relu")(x)
    
    # ========================================================================
    # POOLING AND HEAD
    # ========================================================================
    avg_pool = layers.GlobalAveragePooling1D()(x)
    max_pool = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([avg_pool, max_pool])
    x = layers.Dropout(config.dropout_rate)(x)
    
    x = layers.Dense(
        config.dense_units, 
        activation="relu",
        kernel_regularizer=regularizers.l2(config.l2_weight)
    )(x)
    x = layers.Dropout(config.dropout_rate)(x)
    
    # ========================================================================
    # BINARY OUTPUT
    # ========================================================================

    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
    
    return Model(inputs, outputs)
