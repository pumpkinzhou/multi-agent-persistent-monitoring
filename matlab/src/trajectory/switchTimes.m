function switchTime = switchTimes(theta, W, s0)
%SWITCHTIMES  Times an agent reaches and leaves each switching point.
%
%   Returns [arrive_1, leave_1, arrive_2, leave_2, ...] (length 2*numel(theta)).
%   The agent moves at unit speed to theta(k), dwells W(k), then continues.

theta = theta(:)';  W = W(:)';
N = numel(theta);
% arrival(k) = arrival(k-1) + W(k-1) + |theta(k-1) - theta(k)|
arrival = cumsum([abs(theta(1) - s0), W(1:N-1) + abs(diff(theta))]);
leave = arrival + W;

switchTime = zeros(1, 2*N);
switchTime(1:2:end) = arrival;
switchTime(2:2:end) = leave;
end
