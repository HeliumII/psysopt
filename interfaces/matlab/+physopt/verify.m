function report = verify(fun, jac, x, lower, upper, parameter)
%VERIFY Check a scalar objective gradient at x using the native verifier.
if nargin < 4, lower = -inf(size(x)); end
if nargin < 5, upper = inf(size(x)); end
if nargin < 6, parameter = []; end
report = physopt_mex('verify', fun, jac, x, lower, upper, parameter);
end
