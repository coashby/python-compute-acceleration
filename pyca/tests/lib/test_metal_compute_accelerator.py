import logging
import numpy as np
import pathlib
import pytest

from pyca.lib.metal_compute_accelerator import MetalComputeAccelerator

_logger = logging.getLogger(__name__)


@pytest.fixture
def default_metal_compute_accelerator():
    return MetalComputeAccelerator()


@pytest.fixture
def log_kernel(shared_datadir):
    return shared_datadir / 'log.metal'


@pytest.fixture
def scalar_multiply_kernel(shared_datadir):
    return shared_datadir / 'scalar-multiply.metal'


@pytest.fixture
def scalar_multiply_kernel_str(shared_datadir):
    kernel_str = None
    kernel_file_path = shared_datadir / 'scalar-multiply.metal'
    with open(kernel_file_path, 'r', encoding='utf-8') as o_file:
        kernel_str = o_file.read()

    return kernel_str


class TestMetalComputeAccelerator:
    """TestMetalComputeAccelerator"""

    @staticmethod
    def test_available_devices():
        available_devices = MetalComputeAccelerator.available_devices()
        number_available_devices = len(available_devices)
        if not MetalComputeAccelerator.platform_supported():
            assert number_available_devices == 0
        else:
            assert number_available_devices > 0

    @staticmethod
    def test_select_device():
        for compute_device in MetalComputeAccelerator.available_devices():
            metal_compute_accelerator = MetalComputeAccelerator(
                device_name=compute_device.name()
            )
            assert isinstance(
                metal_compute_accelerator, MetalComputeAccelerator
            )

    @staticmethod
    def test_number_threads_on_device():
        if MetalComputeAccelerator.platform_supported():
            assert MetalComputeAccelerator.max_number_threads_on_device() > 0
        else:
            try:
                MetalComputeAccelerator.max_number_threads_on_device()
            except ValueError:
                message = (
                    '[INFO] The current platform does not support Metal. '
                    'The expected ValueError raised by '
                    'MetalComputeAccelerator.max_number_threads_on_device() '
                    'has been caught.'
                )
                _logger.info(message)

    @staticmethod
    def test_load_kernel(
        default_metal_compute_accelerator: MetalComputeAccelerator,
        scalar_multiply_kernel: (str | pathlib.Path),
    ):
        assert len(default_metal_compute_accelerator.available_functions) == 0
        default_metal_compute_accelerator.load_kernel(scalar_multiply_kernel)
        assert len(default_metal_compute_accelerator.available_functions) == 1

    @staticmethod
    def test_load_kernel_str(
        default_metal_compute_accelerator: MetalComputeAccelerator,
        scalar_multiply_kernel_str: str,
    ):
        assert len(default_metal_compute_accelerator.available_functions) == 0
        default_metal_compute_accelerator.load_kernel_str(
            scalar_multiply_kernel_str
        )
        assert len(default_metal_compute_accelerator.available_functions) == 1

    @staticmethod
    def test_release(
        default_metal_compute_accelerator: MetalComputeAccelerator,
        scalar_multiply_kernel: (str | pathlib.Path),
    ):
        default_metal_compute_accelerator.load_kernel(scalar_multiply_kernel)
        assert len(default_metal_compute_accelerator.available_functions) == 1
        default_metal_compute_accelerator.release()
        assert len(default_metal_compute_accelerator.available_functions) == 0

    @staticmethod
    def test_set_args(
        default_metal_compute_accelerator: MetalComputeAccelerator,
        scalar_multiply_kernel: (str | pathlib.Path),
    ):
        default_metal_compute_accelerator.load_kernel(scalar_multiply_kernel)
        input_size = 1024
        x_in = list(range(0, input_size))
        a = 2
        default_metal_compute_accelerator.set_args(
            'scalar_multiply',
            x_in,
            a,
        )

    @staticmethod
    def test_scalar_multiply_kernel(
        default_metal_compute_accelerator: MetalComputeAccelerator,
        scalar_multiply_kernel: (str | pathlib.Path),
    ):
        default_metal_compute_accelerator.load_kernel(scalar_multiply_kernel)
        input_size = 1024
        x_in = list(range(0, input_size))
        a = 2
        y_out = [0] * input_size
        default_metal_compute_accelerator.set_args(
            'scalar_multiply',
            x_in,
            a,
            y_out,
        )
        default_metal_compute_accelerator.execute()
        y_out = default_metal_compute_accelerator.get_buffer(buffer_index=2)

        assert y_out.size == input_size
        expected_output = a * np.asarray(x_in, dtype=y_out.dtype)
        assert np.array_equal(y_out, expected_output)

    @staticmethod
    def test_log_kernel(
        default_metal_compute_accelerator: MetalComputeAccelerator,
        log_kernel: (str | pathlib.Path),
    ):
        default_metal_compute_accelerator.load_kernel(log_kernel)
        input_size = 1000
        x_in = np.asarray(list(range(0, input_size))) + 1
        y_out = [0] * input_size
        default_metal_compute_accelerator.set_args(
            'log_kernel',
            x_in,
            y_out,
        )
        default_metal_compute_accelerator.execute()
        y_out = default_metal_compute_accelerator.get_buffer(buffer_index=1)

        assert y_out.size == input_size
        expected_output = np.log(np.asarray(x_in, dtype=y_out.dtype))
        assert np.allclose(y_out, expected_output, atol=1e-5)
