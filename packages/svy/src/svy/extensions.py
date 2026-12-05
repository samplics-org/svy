# src/svy/extensions.py

from svy.errors import Code, UsageWarning
from svy.errors._findings import emit_finding

from .core.sample import Sample


__all__ = ["register_sample_accessor"]

# This dictionary holds the registered accessors
# Key: name (e.g., 'sae'), Value: The Class
_sample_accessors = {}


def register_sample_accessor(name):
    """
    Decorator to register a custom accessor for the Sample class.

    Usage:
    @register_sample_accessor("sae")
    class SAEAccessor: ...
    """

    def decorator(accessor_class):
        if hasattr(Sample, name):
            emit_finding(
                UsageWarning(
                    code=Code.ACCESSOR_OVERWRITTEN,
                    title="Accessor overwritten",
                    detail=f"Accessor '{name}' is already defined on Sample. Overwriting.",
                    where="register_sample_accessor",
                )
            )

        _sample_accessors[name] = accessor_class

        # This is the magic:We create a property on the Sample class dynamically
        def accessor_getter(self):
            # Derived samples are shallow copies that inherit this cache; the owner check
            # keeps them from answering with an accessor bound to the parent.
            cache_name = f"_accessor_{name}"
            cached = self.__dict__.get(cache_name)
            if cached is None or cached[0] is not self:
                cached = (self, accessor_class(self))
                self.__dict__[cache_name] = cached
            return cached[1]

        # Attach the property to the Sample class
        setattr(Sample, name, property(accessor_getter))

        return accessor_class

    return decorator
