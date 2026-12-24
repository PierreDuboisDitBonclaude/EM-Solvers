function [coefficients, scaled_rcond, exponent_range] = ...
        equilibrated_solve(matrix, rhs)
row_norm = max(abs(matrix), [], 2);
row_norm(row_norm == 0) = 1;
row_exponent = round(log2(row_norm));
row_scale = pow2(1, row_exponent);
scaled_matrix = bsxfun(@rdivide, matrix, row_scale);
scaled_rhs = rhs ./ row_scale;
column_norm = max(abs(scaled_matrix), [], 1);
column_norm(column_norm == 0) = 1;
column_exponent = round(log2(column_norm));
column_scale = pow2(1, column_exponent);
scaled_matrix = bsxfun(@rdivide, scaled_matrix, column_scale);
scaled_rcond = rcond(scaled_matrix);
scaled_coefficients = scaled_matrix \ scaled_rhs;
coefficients = scaled_coefficients ./ column_scale.';
exponent_range = [min(row_exponent), max(row_exponent), ...
    min(column_exponent), max(column_exponent)];
end
