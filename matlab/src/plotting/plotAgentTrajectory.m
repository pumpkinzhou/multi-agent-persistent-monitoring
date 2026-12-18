function plotAgentTrajectory(theta, W, s0, T, L, color)
%PLOTAGENTTRAJECTORY  Plot agent position vs. time for the (theta, W) trajectory.
%
%   plotAgentTrajectory(theta, W, s0, T, L, color)
%
%   Thick segments: moving at unit speed; thin segments: dwelling at a
%   switching point.  The breakpoints come from switchTimes, so the plot
%   shows exactly the trajectory the model integrates.
%   color: an index into the axes ColorOrder, or a color spec (e.g. 'r').
%   The trajectory must cover [0, T] (it is clipped at T); the axes are set to
%   [0,T] x [0,L] and labelled and titled.

if ischar(color)
    c = color;
else
    order = get(gca, 'ColorOrder');
    c = order(mod(color - 1, size(order, 1)) + 1, :);
end

t   = [0, switchTimes(theta, W, s0)];     % 0, arrive_1, leave_1, arrive_2, ...
pos = [s0, reshape([theta(:)'; theta(:)'], 1, [])];
if t(end) < T
    warning('plotAgentTrajectory:short', ...
            'Trajectory ends at t = %g < T = %g (add switching points).', t(end), T);
end

% clip at T: keep breakpoints up to the first one at or after T and cut there
k = find(t >= T, 1);
if ~isempty(k)
    f = (T - t(k-1)) / (t(k) - t(k-1));              % t(k-1) < T <= t(k)
    t   = [t(1:k-1),   T];
    pos = [pos(1:k-1), pos(k-1) + f*(pos(k) - pos(k-1))];
end
moves  = 1:2:numel(t)-1;                             % segment i joins breakpoints i and i+1
dwells = 2:2:numel(t)-1;
wasHeld = ishold;  hold on
plot(segments(t, moves),  segments(pos, moves),  'Color', c, 'LineWidth', 1.5);
plot(segments(t, dwells), segments(pos, dwells), 'Color', c, 'LineWidth', 0.5);
axis([0, T, 0, L]);
xlabel('Time t');
ylabel('Agent positions');
title('Agent trajectories');
if ~wasHeld, hold off; end        % leave the axes' hold state as we found it
end

function v = segments(x, idx)
% Polyline data for the segments idx, separated by NaN so they plot as one line.
v = [x(idx); x(idx + 1); nan(1, numel(idx))];
v = v(:)';
end
