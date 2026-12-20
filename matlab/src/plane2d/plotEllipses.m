function plotEllipses(P, theta, titleText)
%PLOTELLIPSES  Targets and the ellipse of every agent.
if nargin < 3, titleText = 'elliptical trajectories (dot: start)'; end
hold on
anomaly = linspace(0, 2 * pi, 200)';
agentColors = lines(P.numAgents + 3);
[curveX, curveY] = ellipsePoints(theta, anomaly * ones(1, P.numAgents));
[startX, startY] = ellipsePoints(theta, P.rho0);
for agent = 1:P.numAgents
    plot(curveX(:, agent), curveY(:, agent), '--', 'LineWidth', 2, 'Color', agentColors(agent + 3, :));
    plot(startX(agent), startY(agent), 'o', 'MarkerFaceColor', agentColors(agent + 3, :), 'Color', agentColors(agent + 3, :));
end
plot(P.x(:, 1), P.x(:, 2), 'ko');
for target = 1:P.numTargets
    text(P.x(target, 1) + 0.2, P.x(target, 2) + 0.2, num2str(target), 'FontSize', 8);
end
axis equal;  xlabel('x');  ylabel('y');  title(titleText);
hold off
end
