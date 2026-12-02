def __getattr__(name):
    # Lazy: `from catmood import config` doesn't load the whole pipeline (and classify.py),
    # so the stage demos keep working while classify() is being edited.
    if name == "CatMoodPipeline":
        from .pipeline import CatMoodPipeline
        return CatMoodPipeline
    raise AttributeError(name)
