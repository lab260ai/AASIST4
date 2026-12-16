"""Model registry for AASIST3.1.

This module provides a registry for SSL encoders, bridge layers, and AASIST models.
Models can be registered and retrieved by name.
"""

from typing import Dict, Callable, Any, Type, Optional
import torch.nn as nn


class ModelRegistry:
    """Registry for models, bridges, and encoders."""

    _ssl_encoders: Dict[str, Type[nn.Module]] = {}
    _bridges: Dict[str, Type[nn.Module]] = {}
    _aasist_models: Dict[str, Type[nn.Module]] = {}

    @classmethod
    def register_ssl_encoder(cls, name: str) -> Callable:
        """Register an SSL encoder class by name."""
        def inner_wrapper(wrapped_class: Type[nn.Module]) -> Type[nn.Module]:
            if name in cls._ssl_encoders:
                raise ValueError(f"SSL encoder with name '{name}' already exists")
            cls._ssl_encoders[name] = wrapped_class
            return wrapped_class
        return inner_wrapper

    @classmethod
    def register_bridge(cls, name: str) -> Callable:
        """Register a bridge class by name."""
        def inner_wrapper(wrapped_class: Type[nn.Module]) -> Type[nn.Module]:
            if name in cls._bridges:
                raise ValueError(f"Bridge with name '{name}' already exists")
            cls._bridges[name] = wrapped_class
            return wrapped_class
        return inner_wrapper

    @classmethod
    def register_aasist(cls, name: str) -> Callable:
        """Register an AASIST model class by name."""
        def inner_wrapper(wrapped_class: Type[nn.Module]) -> Type[nn.Module]:
            if name in cls._aasist_models:
                raise ValueError(f"AASIST model with name '{name}' already exists")
            cls._aasist_models[name] = wrapped_class
            return wrapped_class
        return inner_wrapper

    @classmethod
    def get_ssl_encoder(cls, name: str) -> Type[nn.Module]:
        """Get an SSL encoder class by name."""
        if name not in cls._ssl_encoders:
            raise ValueError(f"SSL encoder with name '{name}' not found")
        return cls._ssl_encoders[name]

    @classmethod
    def get_bridge(cls, name: str) -> Type[nn.Module]:
        """Get a bridge class by name."""
        if name not in cls._bridges:
            raise ValueError(f"Bridge with name '{name}' not found")
        return cls._bridges[name]

    @classmethod
    def get_aasist(cls, name: str) -> Type[nn.Module]:
        """Get an AASIST model class by name."""
        if name not in cls._aasist_models:
            raise ValueError(f"AASIST model with name '{name}' not found")
        return cls._aasist_models[name]

    @classmethod
    def list_ssl_encoders(cls) -> list:
        """List all registered SSL encoders."""
        return list(cls._ssl_encoders.keys())

    @classmethod
    def list_bridges(cls) -> list:
        """List all registered bridges."""
        return list(cls._bridges.keys())

    @classmethod
    def list_aasist_models(cls) -> list:
        """List all registered AASIST models."""
        return list(cls._aasist_models.keys())

    @classmethod
    def create_model(cls, config: dict) -> nn.Module:
        """Create a model from a configuration.

        Args:
            config: A dictionary containing the model configuration.
                Expected structure:
                {
                    "ssl_encoder": {
                        "name": "name of the ssl encoder",
                        "params": {
                            # parameters for the ssl encoder
                        }
                    },
                    "bridge": {
                        "name": "name of the bridge",
                        "params": {
                            # parameters for the bridge
                        }
                    },
                    "aasist": {
                        "name": "name of the aasist model",
                        "params": {
                            # parameters for the aasist model
                        }
                    }
                }

        Returns:
            A fully initialized model.
        """
        from ..wrappers import FullModel

        ssl_encoder_config = config.get("ssl_encoder", {})
        bridge_config = config.get("bridge", {})
        aasist_config = config.get("aasist", {})

        # Get the classes
        ssl_encoder_class = cls.get_ssl_encoder(ssl_encoder_config.get("name"))
        bridge_class = cls.get_bridge(bridge_config.get("name"))
        aasist_class = cls.get_aasist(aasist_config.get("name"))

        # Initialize the components
        ssl_encoder = ssl_encoder_class(**ssl_encoder_config.get("params", {}))
        bridge = bridge_class(**bridge_config.get("params", {}))
        aasist = aasist_class(**aasist_config.get("params", {}))

        # Create the full model
        model = FullModel(
            ssl_encoder,
            bridge,
            aasist,
            feature_augmentation=config.get("feature_augmentation"),
        )
        if config.get("ssl_training") is not None:
            from ..ssl_training import configure_ssl_training
            configure_ssl_training(model, config["ssl_training"])
        return model
