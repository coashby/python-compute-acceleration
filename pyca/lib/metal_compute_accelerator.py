import logging
import Metal
import os

from pyca.lib.compute_accelerator import ComputeAccelerator

_logger = logging.getLogger(__name__)


class MetalComputeAccelerator(ComputeAccelerator):
    """MetalComputeAccelerator"""

    def __init__(
        self,
        device_name: str = None,
        kernel_source_file_path: (str | os.PathLike) = None,
    ):
        super().__init__(
            device_name=device_name,
            kernel_source_file_path=kernel_source_file_path,
        )

    @staticmethod
    def _get_max_number_threads_from_device(compute_device) -> int:
        device_dimensions = compute_device.maxThreadsPerThreadgroup()
        return max(
            [
                device_dimensions.width,
                device_dimensions.height,
                device_dimensions.depth,
            ]
        )

    def _load_kernel_str(self, kernel_source_str: str) -> any:
        return self._compute_device.newLibraryWithSource_options_error_(
            kernel_source_str, None, None
        )[0]

    def _load_kernel_function_map(self, kernel_binary):
        function_names = kernel_binary.functionNames()
        for function_name in function_names:
            self._kernel_function_map[function_name] = (
                kernel_binary.newFunctionWithName_(function_name)
            )

    def _release(self):
        self._compute_device = None

    def init(self, device_name=None, kernel_source_file_path=None, **kwargs):
        available_devices = self.available_devices()
        for device in available_devices:
            self._compute_device_map[device.name()] = device

        if device_name is not None:
            self._set_device(device_name)
        else:
            self._compute_device = Metal.MTLCreateSystemDefaultDevice()

        if kernel_source_file_path is not None:
            self.load_kernel(kernel_source_file_path)

        self._number_available_threads = (
            MetalComputeAccelerator._get_max_number_threads_from_device(
                self._compute_device
            )
        )

    @staticmethod
    def platform_supported() -> bool:
        return Metal.MTLCreateSystemDefaultDevice() is not None

    @staticmethod
    def available_devices() -> list[str]:
        return Metal.MTLCopyAllDevices()

    @staticmethod
    def max_number_threads_on_device(device_name: str = None) -> int:
        compute_device = None
        if device_name is None:
            compute_device = Metal.MTLCreateSystemDefaultDevice()
        else:
            for device in MetalComputeAccelerator.available_devices():
                if device.name == device_name:
                    compute_device = device
                    break

        if compute_device is None:
            message = '[ERROR] A valid device was not initialized.'
            if device_name is not None:
                message += f' The device name: "{device_name}" does not exist.'
            _logger.error(message)
            raise ValueError(message)

        return MetalComputeAccelerator._get_max_number_threads_from_device(
            compute_device
        )

    def set_args(self, function_name: str, *args):
        pass

    def execute(self, function_name: str):
        pass
