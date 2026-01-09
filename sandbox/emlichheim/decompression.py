from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly, resample


class Decompression(object):
    def __init__(self, f_s=281.25e3, f_s_upsampled=2.25e6, f_sig=4.14e5, sig_shape=(2, 71)):
        # to get to a specific sampling frequency it is needed to upsample and then downsample using resample_poly
        frac = Fraction(f_s / f_s_upsampled).limit_denominator()
        self._sample_up_rate = frac.denominator
        self._sample_down_rate = frac.numerator

        # set properties, see comments below:
        self._f_s = f_s
        self._f_s_upsampled = f_s_upsampled
        self._f_lo = f_sig
        self._sig_shape = None
        self.sig_shape = sig_shape  # use setter here to trigger initialize _local_oscillator and initializ_time_axis

    @property
    def f_s(self):
        """sampling frequency [Hz] of the compressed signals"""
        return self._f_s

    @f_s.setter
    def f_s(self, value):
        # pretty basic sanity check, more meant as a placeholder:
        if value < 0:
            raise ValueError("sampling freuqency < 0 is invalid")
        if self._f_s == value:
            return
        else:
            self._f_s = value

    @property
    def f_s_upsampled(self):
        """sampling frequency [Hz] of the decompressed signals"""
        return self._f_s_upsampled

    @f_s_upsampled.setter
    def f_s_upsampled(self, value):
        # pretty basic sanity check, more meant as a placeholder:
        if value < 0:
            raise ValueError("sampling freuqency < 0 is invalid")
        if self._f_s_upsampled == value:
            return
        else:
            self._f_s_upsampled = value
            self._initialize_local_oscillators()

    @property
    def f_lo(self):
        """Local oscillator frequency [Hz]."""
        return self._f_lo

    @f_lo.setter
    def f_lo(self, value):
        # pretty basic sanity check, more meant as a placeholder:
        if value < 0:
            raise ValueError("signal freuqency < 0 is invalid")
        # the given value is the expected signal frequency
        # the local oscillator frequency shifted this value to zero
        # here we need to unshift this back
        # therefore the positive value is used
        if self._f_lo == value:
            return
        else:
            self._f_lo = value
            self._initialize_local_oscillators()

    @property
    def sig_shape(self):
        """Shape of the input signals."""
        return self._sig_shape

    @sig_shape.setter
    def sig_shape(self, value):
        # set the signal shape and the upsampled signal shape according to the calculated sample_rate

        if self._sig_shape == value:
            return

        self._sig_shape = value

        # the up- and downsampling returns an array with length equivalent to the original length times the sample_rate
        self._sample_length = int(np.ceil(value[1] * self._sample_up_rate / self._sample_down_rate))

        # upsampled shape
        self._sig_upsampled_shape = (value[0], self._sample_length)
        self._initialize_time_axis()
        self._initialize_local_oscillators()

    def _check_shape(self, *data_args):
        """check if all input data have the correct shape"""

        # check for same size of input data
        if not all(np.shape(_arg) == np.shape(data_args[0]) for _arg in data_args):
            raise ValueError("All parameters must have the same shape.")

        # iterate through input data
        for data in data_args:
            # check for one dimensional data and update data type
            if data.ndim == 1:
                data = np.expand_dims(data, 0)

            # check with initial shape
            if not data.shape == self.sig_shape:
                self.sig_shape = data.shape

        return data

    def _initialize_time_axis(self):
        """Calculate time axis of the downsampled input signals."""

        start = np.zeros(self.sig_shape[0])
        stop = np.ones(self.sig_shape[0]) * self.sig_shape[-1] / self.f_s
        self._t = np.linspace(start, stop, self.sig_shape[-1], endpoint=False, axis=1)

    @property
    def time_axis(self):
        """ " Time axis of the input signals and the local oscillators."""
        return self._t

    def _initialize_local_oscillators(self):
        """Pre-calculate sine and cosine oscillations for later use."""

        # calculate time axis according to the sampling frequency for the upsampled data
        # order = len(filter_params()) - 1
        # t_vec = np.arange(0, self._sig_upsampled_shape[1] + order, 1)
        # t_vec = t_vec[order:] / float(self.f_s_upsampled)
        t_vec = np.arange(0, self._sig_upsampled_shape[1], 1)
        t_vec = t_vec / float(self.f_s_upsampled)

        # calculate arrays with the sine and cosine oscillations in the last dimension:
        self._i_lo = np.ones(self._sig_upsampled_shape) * np.cos(2.0 * np.pi * self.f_lo * t_vec)
        self._q_lo = np.ones(self._sig_upsampled_shape) * np.sin(2.0 * np.pi * self.f_lo * t_vec)

    def _unshift_fwd(self, data):
        """unshift signal and calculate the forward directed signal in the time domain"""
        # shift by -f_lo to unshift the signal
        real_data_shifted = np.real(data) * self._i_lo
        imag_data_shifted = np.imag(data) * self._q_lo

        # calculate the forward directed signal as seen in the time domain
        time_domain_forward_signal = np.add(real_data_shifted, imag_data_shifted)

        return time_domain_forward_signal

    def _unshift_bwd(self, data):
        """unshift signal and calculate the forward directed signal in the time domain"""
        # shift by -f_lo to unshift the signal
        real_data_shifted = np.real(data) * self._i_lo
        imag_data_shifted = np.imag(data) * self._q_lo

        # calculate the forward directed signal as seen in the time domain
        time_domain_forward_signal = np.subtract(real_data_shifted, imag_data_shifted)

        return time_domain_forward_signal

    def decompress_iq(self, iq_data, direction, t=None):
        # check shape and update data if it is one dimensional
        iq_data = self._check_shape(iq_data)

        # upsample to Bienenstich sampling rate
        if t is None:
            # if no time array is passed, use resample_poly
            iq_data_up = resample_poly(
                iq_data, self._sample_up_rate, self._sample_down_rate, axis=1
            )
        else:
            # if time array is passed use resample
            iq_data_up, t_up = resample(iq_data, self._sample_length, t=t, axis=1)

        if direction == "fwd":
            time_domain_data = self._unshift_fwd(iq_data_up)
        elif direction == "bwd":
            time_domain_data = self._unshift_bwd(iq_data_up)

        if t is None:
            return time_domain_data
        else:
            return t_up, time_domain_data
