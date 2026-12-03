target = [3; -1];
weights = [1; 2];
value = @(x,t) sum(weights .* (x-t).^2);
gradient = @(x,t) 2 .* weights .* (x-t);
r = physopt.minimize(value, gradient, [1;1], [0;0], [2;4], target);
disp(r.x)
disp(r.objective)
