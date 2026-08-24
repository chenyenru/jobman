from jobman.naming import tpu_resource_name


def test_explicit_region_accelerator_machine_prefix_is_preserved():
    assert (
        tpu_resource_name("rebecca", "europe-west4-v6e-8-machine", 0)
        == "rebecca-europe-west4-v6e-8-machine-1"
    )
    assert (
        tpu_resource_name(
            "rebecca", "europe-west4-v6e-8-machine", 7, index_start=9
        )
        == "rebecca-europe-west4-v6e-8-machine-16"
    )


def test_ordinary_queue_names_keep_the_jobman_namespace():
    assert tpu_resource_name("alice", "training", 0) == "alice-jobman-training-1"
