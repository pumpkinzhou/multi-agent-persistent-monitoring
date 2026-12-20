function [posX, posY] = ellipsePoints(theta, anomaly)
%ELLIPSEPOINTS  Positions on the ellipses: theta N x 5, anomaly n x N -> posX, posY n x N.
centreX = theta(:, 1)';  centreY = theta(:, 2)';
semiMajor = theta(:, 3)';  semiMinor = theta(:, 4)';  orientation = theta(:, 5)';
cosAnomaly = cos(anomaly);  sinAnomaly = sin(anomaly);
posX = centreX + semiMajor .* cosAnomaly .* cos(orientation) - semiMinor .* sinAnomaly .* sin(orientation);
posY = centreY + semiMajor .* cosAnomaly .* sin(orientation) + semiMinor .* sinAnomaly .* cos(orientation);
end
