function result = minimize(fun, jac, x0, lower, upper, parameter)
%MINIMIZE Solve a box-constrained objective using real double column vectors.
if nargin < 4, lower = -inf(size(x0)); end
if nargin < 5, upper = inf(size(x0)); end
if nargin < 6, parameter = []; end
result = physopt_mex('minimize', fun, jac, x0, lower, upper, parameter);
end
