use std::rc::Rc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    U32,
    I64,
}

impl DType {
    pub fn size_in_bytes(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::U32 => 4,
            DType::I64 => 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Metal,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    BroadcastMismatch { lhs: Shape, rhs: Shape },
    DTypeMismatch { lhs: DType, rhs: DType },
    DeviceMismatch { lhs: Device, rhs: Device },
    MatmulShapeMismatch { lhs: Shape, rhs: Shape },
    InvalidDim { dim1: usize, dim2: usize },
    ReshapeMismatch { lhs: Shape, rhs: Shape },
    DimOutOfRange {dim: usize, rank: usize},
    NotThreeDim,
    BatchOutOfRange{batch: usize}
}

#[derive(Debug, Clone)]
pub enum CpuStorage {
    F32(Vec<f32>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape(Vec<usize>);

impl Shape {
    pub fn new(dims: &[usize]) -> Self {
        Shape(dims.to_vec())
    }

    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    pub fn rank(&self) -> usize {
        self.0.len()
    }

    pub fn elem_count(&self) -> usize {
        self.0.iter().product()
    }

    pub fn unravel_index(&self, flat: usize) -> Vec<usize> {
        let strides = self.strides();
        (0..self.rank())
            .map(|d| (flat / strides[d]) % self.0[d])
            .collect()
    }

    pub fn strides(&self) -> Vec<usize> {
        let mut strides = vec![1; self.rank()]; // e.g. rank 3 -> [1, 1, 1]
        for i in (1..self.rank()).rev() {
            strides[i - 1] = strides[i] * self.0[i] // e.g. strides[1] = strides[2] * dims[2]
        }
        strides
    }

    pub fn broadcast_shape(&self, other: &Shape) -> Option<Shape> {
        let rank = self.rank().max(other.rank());
        let mut dims = Vec::with_capacity(rank);

        for i in 0..rank {
            let a = if i < rank - self.rank() {
                // i = 0
                1
            } else {
                self.0[i - (rank - self.rank())]
            };

            let b = if i < rank - other.rank() {
                1
            } else {
                other.0[i - (rank - other.rank())]
            };

            let dim = if a == b {
                a
            } else if a == 1 {
                b
            } else if b == 1 {
                a
            } else {
                return None;
            };

            dims.push(dim);
        }

        Some(Shape(dims))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    shape: Shape,
    strides: Vec<usize>,
    offset: usize,
}

impl Layout {
    pub fn contiguous(shape: Shape) -> Self {
        let strides = shape.strides();
        Self {
            shape,
            strides,
            offset: 0,
        }
    }

    pub fn is_contiguous(&self) -> bool {
        self.strides() == self.shape().strides()
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        self.strides.as_slice()
    }

    pub fn start_offset(&self) -> usize {
        self.offset
    }

    pub fn index_to_offset(&self, index: &[usize]) -> Option<usize> {
        if index.len() != self.shape.rank() {
            return None;
        }

        let dims = self.shape.dims();
        let mut offset = self.offset;

        for dim in 0..index.len() {
            let i = index[dim];
            if i >= dims[dim] {
                return None;
            }

            offset += i * self.strides[dim];
        }

        Some(offset)
    }

    fn broadcast_strides(&self, target: &Shape) -> Vec<usize> {
        let mut out = vec![0; target.rank()];
        let offset = target.rank() - self.shape.rank();

        for d in offset..target.rank() {
            let i = d - offset;
            if self.shape.dims()[i] != 1 {
                out[d] = self.strides[i];
            }
        }

        out
    }

    pub fn transpose(&self, dim1: usize, dim2: usize) -> Option<Layout> {
        if dim1 >= self.shape().rank() || dim2 >= self.shape().rank() {
            return None;
        }

        let mut dims = self.shape().dims().to_vec();
        let mut strides = self.strides.clone();

        dims.swap(dim1, dim2);
        strides.swap(dim1, dim2);

        Some(Layout {
            shape: Shape(dims),
            strides: strides,
            offset: self.offset,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    storage: Rc<CpuStorage>,
    layout: Layout,
    dtype: DType,
    device: Device,
}

impl Tensor {
    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Self {
        let shape = Shape::new(shape);
        assert_eq!(data.len(), shape.elem_count());

        Self {
            storage: Rc::new(CpuStorage::F32(data)),
            layout: Layout::contiguous(shape),
            dtype: DType::F32,
            device: Device::Cpu,
        }
    }

    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn to_vec(&self) -> Vec<f32> {
        match &*self.storage {
            CpuStorage::F32(data) => {
                let strides = self.layout.strides();
                let count = self.layout.shape().elem_count();
                let mut out = Vec::with_capacity(count);

                for flat in 0..count {
                    let mut offset = self.layout.start_offset();
                    let index = self.shape().unravel_index(flat);
                    for d in 0..self.layout.shape().rank() {
                        offset += index[d] * strides[d]
                    }

                    out.push(data[offset]);
                }

                out
            }
        }
    }

    pub fn get(&self, index: &[usize]) -> Option<f32> {
        let offset = self.layout.index_to_offset(index)?;

        match &*self.storage {
            CpuStorage::F32(data) => data.get(offset).copied(),
        }
    }

    pub fn elementwise(
        &self,
        other: &Tensor,
        op: impl Fn(f32, f32) -> f32,
    ) -> Result<Tensor, TensorError> {
        if self.dtype != other.dtype {
            return Err(TensorError::DTypeMismatch {
                lhs: self.dtype,
                rhs: other.dtype,
            });
        }

        if self.device != other.device {
            return Err(TensorError::DeviceMismatch {
                lhs: self.device,
                rhs: other.device,
            });
        }

        let out_shape = match self.shape().broadcast_shape(other.shape()) {
            Some(shape) => shape,
            None => {
                return Err(TensorError::BroadcastMismatch {
                    lhs: self.shape().clone(),
                    rhs: other.shape().clone(),
                });
            }
        };

        match (&*self.storage, &*other.storage) {
            (CpuStorage::F32(a), CpuStorage::F32(b)) => {
                let out_dims = out_shape.dims();
                let a_strides = self.layout.broadcast_strides(&out_shape);
                let b_strides = other.layout.broadcast_strides(&out_shape);

                let mut data = Vec::with_capacity(out_shape.elem_count());

                for flat in 0..out_shape.elem_count() {
                    let mut offset_a = self.layout.start_offset();
                    let mut offset_b = other.layout.start_offset();
                    let out_index = out_shape.unravel_index(flat);
                    for d in 0..out_shape.rank() {
                        offset_a += out_index[d] * a_strides[d];
                        offset_b += out_index[d] * b_strides[d];
                    }

                    data.push(op(a[offset_a], b[offset_b]));
                }

                Ok(Tensor::from_vec(data, out_dims))
            }
        }
    }
    pub fn add(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |x, y| x + y)
    }

    pub fn mul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |x, y| x * y)
    }

    pub fn sub(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |x, y| x - y)
    }

    pub fn div(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |x, y| x / y)
    }

    fn map_elements(&self, f: impl Fn(f32) -> f32) -> Tensor {
        let out = self.to_vec().into_iter().map(f).collect();
        Tensor::from_vec(out, self.shape().dims())
    }

    pub fn add_scalar(&self, scalar: f32) -> Tensor {
        self.map_elements(|x| x + scalar)
    }

    pub fn mul_scalar(&self, scalar: f32) -> Tensor {
        self.map_elements(|x| x * scalar)
    }

    pub fn exp(&self) -> Tensor {
        self.map_elements(|x| x.exp())
    }

    pub fn sqrt(&self) -> Tensor {
        self.map_elements(|x| x.sqrt())
    }

    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        if self.dtype != other.dtype {
            return Err(TensorError::DTypeMismatch {
                lhs: self.dtype,
                rhs: other.dtype,
            });
        }

        if self.device != other.device {
            return Err(TensorError::DeviceMismatch {
                lhs: self.device,
                rhs: other.device,
            });
        }

        let (a_dims, b_dims) = (self.shape().dims(), other.shape().dims());

        if a_dims.len() != 2 || b_dims.len() != 2 || a_dims[1] != b_dims[0] {
            return Err(TensorError::MatmulShapeMismatch {
                lhs: self.shape().clone(),
                rhs: other.shape().clone(),
            });
        }
        let (m, k, n) = (a_dims[0], a_dims[1], b_dims[1]);
        let (a_s, b_s) = (self.layout.strides(), other.layout.strides());

        match (&*self.storage, &*other.storage) {
            (CpuStorage::F32(a), CpuStorage::F32(b)) => {
                let mut data = Vec::with_capacity(m * n);
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0;
                        for t in 0..k {
                            let ia = self.layout.start_offset() + i * a_s[0] + t * a_s[1];
                            let ib = other.layout.start_offset() + j * b_s[1] + t * b_s[0];
                            acc += a[ia] * b[ib];
                        }
                        data.push(acc);
                    }
                }
                Ok(Tensor::from_vec(data, &[m, n]))
            }
        }
    }

    pub fn transpose(&self, dim1: usize, dim2: usize) -> Result<Tensor, TensorError> {
        let layout: Layout = self
            .layout
            .transpose(dim1, dim2)
            .ok_or(TensorError::InvalidDim { dim1, dim2 })?;
        Ok(Tensor {
            storage: Rc::clone(&self.storage),
            layout: layout,
            dtype: self.dtype,
            device: self.device,
        })
    }

    pub fn reshape(&self, new_dims: &Vec<usize>) -> Result<Tensor, TensorError> {
        let new_shape = Shape::new(new_dims);
        if new_shape.elem_count() != self.shape().elem_count() {
            return Err(TensorError::ReshapeMismatch {
                lhs: self.shape().clone(),
                rhs: new_shape.clone(),
            });
        }

        if self.layout.is_contiguous() {
            let mut layout = Layout::contiguous(new_shape);
            layout.offset = self.layout.start_offset();
            Ok(Tensor {
                storage: Rc::clone(&self.storage),
                layout: layout,
                dtype: self.dtype,
                device: self.device,
            })
        } else {
            Ok(Tensor::from_vec(self.to_vec(), new_dims))
        }
    }

    pub fn sum_dim(&self, dim: usize, keep_dim: bool) -> Result<Tensor,TensorError> {
        self.reduce_dim(dim, keep_dim, |x,y| x + y, 0.0)
    }

    pub fn max_dim(&self, dim: usize,keep_dim: bool) -> Result<Tensor, TensorError> {
        self.reduce_dim(dim, keep_dim, |x,y|x.max(y), f32::NEG_INFINITY)
    }

    fn reduce_dim(&self, dim: usize, keep_dim: bool, f: impl Fn(f32,f32) -> f32, init: f32) -> Result<Tensor, TensorError>{
        if self.shape().rank() <= dim {
            return Err(TensorError::DimOutOfRange{dim:dim, rank:self.shape().rank()});
        }

        let mut keep_dims = self.shape().dims().to_vec();

        keep_dims[dim] = 1;
        let keep_shape = Shape::new(&keep_dims);
        let strides = self.layout.strides();

        match &*self.storage {
            CpuStorage::F32(data) => {
                let mut out = Vec::with_capacity(keep_shape.elem_count());
                for flat in 0..keep_shape.elem_count() {
                    let index = keep_shape.unravel_index(flat);
                    let mut base = self.layout.start_offset();
                    for d in 0..self.shape().dims().len() {
                        base += index[d] * strides[d]
                    }

                    let mut acc = init;
                    for t in 0..self.shape().dims()[dim] {
                        acc = f(acc, data[base + t * strides[dim]])
                    }

                    out.push(acc);
                }
                let mut out_dims: Vec<usize> = keep_dims ;
                if !keep_dim {
                    out_dims.remove(dim);
                }
                Ok(Tensor::from_vec(out, &out_dims))
            }
        }
    }

    pub fn mean_dim(&self, dim: usize, keep_dim: bool) -> Result<Tensor, TensorError> {
        if self.shape().rank() <= dim {
            return Err(TensorError::DimOutOfRange{dim:dim, rank:self.shape().rank()});
        }

        let mut keep_dims = self.shape().dims().to_vec();
        keep_dims[dim] = 1;

        let keep_shape = Shape::new(&keep_dims);
        let strides = self.layout.strides();

        match &*self.storage {
            CpuStorage::F32(data) => {
                let mut out = Vec::with_capacity(keep_shape.elem_count());

                for flat in 0..keep_shape.elem_count(){
                    let index = keep_shape.unravel_index(flat);

                    let mut base = self.layout.start_offset();
                    for d in 0..self.shape().dims().len(){
                        base += index[d] * strides[d];
                    }

                    let mut acc = 0.0;
                    for t in 0..self.shape().dims()[dim] {
                        acc += data[base + t * strides[dim]];
                    }
                    acc = acc / self.shape().dims()[dim] as f32;

                    out.push(acc);
                }
                let mut out_dims: Vec<usize> = keep_dims ;
                if !keep_dim {
                    out_dims.remove(dim);
                }
                Ok(Tensor::from_vec(out, &out_dims)
)
            }
        }
    }

    pub fn softmax(&self, dim: usize) -> Result<Tensor, TensorError> {
        let max = self.max_dim(dim, true)?;
        let sub = self.sub(&max)?;
        let exp = sub.exp();
        let sum = exp.sum_dim(dim, true)?;
        exp.div(&sum)
    }

    pub fn batch_matrix(&self, batch: usize) -> Result<Tensor, TensorError> {
        let dims = self.shape().dims();
        if dims.len() != 3 {
            return Err(TensorError::NotThreeDim);
        }
        if batch >= dims[0] {
            return Err(TensorError::BatchOutOfRange { batch });
        }

        let strides = self.layout.strides();
        let layout = Layout {
            shape: Shape::new(&dims[1..]),
            strides: strides[1..].to_vec(),
            offset: self.layout.start_offset() + batch * strides[0],
        };
        Ok(Tensor {
            storage: Rc::clone(&self.storage),
            layout,
            dtype: self.dtype,
            device: self.device,
        })
    }

    pub fn batch_matmul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        let dims_a = self.shape().dims();
        if dims_a.len() != 3 {
            return Err(TensorError::NotThreeDim);
        }

        let dims_b = other.shape().dims();
        if dims_b.len() != 3 {
            return Err(TensorError::NotThreeDim);
        }

        if dims_a[0] != dims_b[0] || dims_a[2] != dims_b[1] {
            return Err(TensorError::MatmulShapeMismatch { lhs: self.shape().clone(), rhs: other.shape().clone()});
        }

        let mut data = Vec::new();
        for batch in 0..dims_a[0] {
            let a_batch = self.batch_matrix(batch)?;
            let b_batch = other.batch_matrix(batch)?;
            let c_batch = a_batch.matmul(&b_batch)?;
            data.extend(c_batch.to_vec());
        }
        Ok(Tensor::from_vec(data, &[dims_a[0], dims_a[1], dims_b[2]]))
    }
}

#[cfg(test)]
mod tests {
    use std::vec;

    use super::*;
    #[test]
    fn shape_basics() {
        let s = Shape::new(&[2, 3, 4]);
        assert_eq!(s.rank(), 3);
        assert_eq!(s.elem_count(), 24);
        assert_eq!(s.dims(), &[2, 3, 4]);
    }

    #[test]
    fn dtype_sizes() {
        assert_eq!(DType::F32.size_in_bytes(), 4);
        assert_eq!(DType::F16.size_in_bytes(), 2);
        assert_eq!(DType::U32.size_in_bytes(), 4);
        assert_eq!(DType::I64.size_in_bytes(), 8);
    }

    #[test]
    fn shape_strides() {
        let s = Shape::new(&[2, 3, 4]);
        assert_eq!(s.strides(), vec![12, 4, 1]);
        assert_eq!(s.elem_count(), 24);
        assert_eq!(Shape::new(&[]).strides(), Vec::<usize>::new());
        assert_eq!(Shape::new(&[]).elem_count(), 1);
    }

    #[test]
    fn layout_contiguous() {
        let layout = Layout::contiguous(Shape::new(&[2, 3, 4]));
        assert_eq!(layout.shape.rank(), 3);
        assert_eq!(layout.strides(), &[12, 4, 1]);
        assert_eq!(layout.start_offset(), 0);
    }

    #[test]
    fn tensor_basics() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape = &[2, 3];
        let t = Tensor::from_vec(data, shape);
        assert_eq!(t.shape().rank(), 2);
        assert_eq!(t.shape().elem_count(), 6);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.device(), Device::Cpu);
        assert_eq!(t.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let scalar = Tensor::from_vec(vec![3.14], &[]);
        assert_eq!(scalar.shape().rank(), 0);
        assert_eq!(scalar.shape().elem_count(), 1);

        let cloned = t.clone();
        assert_eq!(cloned.shape().elem_count(), 6);
    }

    #[test]
    fn tensor_get() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

        assert_eq!(t.get(&[0, 0]), Some(1.0));
        assert_eq!(t.get(&[0, 2]), Some(3.0));
        assert_eq!(t.get(&[1, 0]), Some(4.0));
        assert_eq!(t.get(&[1, 2]), Some(6.0));

        assert_eq!(t.get(&[2, 0]), None); // axis 0 out of bounds
        assert_eq!(t.get(&[0, 3]), None); // axis 1 out of bounds
        assert_eq!(t.get(&[0]), None); // wrong number of indices

        let scalar = Tensor::from_vec(vec![3.14], &[]);
        assert_eq!(scalar.get(&[]), Some(3.14));
        assert_eq!(scalar.get(&[0]), None);
    }

    #[test]
    fn tensor_add() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[2, 3]);
        let c = a.add(&b).unwrap();

        assert_eq!(c.to_vec(), vec![11.0, 22.0, 33.0, 44.0, 55.0, 66.0]);
        assert_eq!(c.shape().dims(), &[2, 3]);
        assert_eq!(c.dtype(), DType::F32);
        assert_eq!(c.device(), Device::Cpu);

        // the original tensor is neither moved nor modified
        assert_eq!(a.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
    #[test]
    fn tensor_mul() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], &[2, 2]);

        let c = a.mul(&b).unwrap();

        assert_eq!(c.to_vec(), vec![10.0, 40.0, 90.0, 160.0]);
        assert_eq!(c.shape().dims(), &[2, 2]);

        // the original tensor is not modified
        assert_eq!(a.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn tensor_sub_div() {
        let a = Tensor::from_vec(vec![10.0, 20.0, 30.0], &[3]);
        let b = Tensor::from_vec(vec![1.0, 2.0, 5.0], &[3]);

        let c = a.sub(&b).unwrap();
        assert_eq!(c.to_vec(), vec![9.0, 18.0, 25.0]);

        let d = a.div(&b).unwrap();
        assert_eq!(d.to_vec(), vec![10.0, 10.0, 6.0]);
    }

    #[test]
    fn tensor_scalar_ops() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]);

        let b = a.mul_scalar(2.0);
        assert_eq!(b.to_vec(), vec![2.0, 4.0, 6.0]);

        let c = a.add_scalar(10.0);
        assert_eq!(c.to_vec(), vec![11.0, 12.0, 13.0]);

        // the original tensor is unchanged
        assert_eq!(a.to_vec(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn shape_broadcast() {
        let a = Shape::new(&[2, 3]);

        let b = Shape::new(&[3]);
        assert_eq!(a.broadcast_shape(&b), Some(Shape::new(&[2, 3])));

        let c = Shape::new(&[1, 3]);
        assert_eq!(a.broadcast_shape(&c), Some(Shape::new(&[2, 3])));

        let d = Shape::new(&[2, 1]);
        let e = Shape::new(&[1, 3]);
        assert_eq!(d.broadcast_shape(&e), Some(Shape::new(&[2, 3])));

        let f = Shape::new(&[2]);
        assert!(a.broadcast_shape(&f).is_none());

        let scalar = Shape::new(&[]);
        assert_eq!(scalar.broadcast_shape(&a), Some(Shape::new(&[2, 3])));
    }

    #[test]
    fn tensor_add_broadcast() {
        let a: Tensor = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0], &[3]);

        let c = a.add(&b).unwrap();
        assert_eq!(c.shape().dims(), &[2, 3]);
        assert_eq!(c.to_vec(), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

        // scalar [] broadcast
        let scalar = Tensor::from_vec(vec![2.0], &[]);
        let d = a.mul(&scalar).unwrap();
        assert_eq!(d.to_vec(), vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);

        // [2] + [1,2] -> [1,2]
        let row = Tensor::from_vec(vec![10.0, 20.0], &[2]);
        let matrix = Tensor::from_vec(vec![1.0, 2.0], &[1, 2]);
        let e = row.add(&matrix).unwrap();
        assert_eq!(e.shape().dims(), &[1, 2]);
        assert_eq!(e.to_vec(), vec![11.0, 22.0]);
    }

    #[test]
    fn tensor_matmul() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape().dims(), &[2, 2]);
        assert_eq!(c.to_vec(), vec![58.0, 64.0, 139.0, 154.0]);

        // a square matrix times the identity equals itself
        let m = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let eye = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        assert_eq!(m.matmul(&eye).unwrap().to_vec(), vec![1.0, 2.0, 3.0, 4.0]);

        // [1,3] x [3,1] -> [1,1] (dot product)
        let row = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[1, 3]);
        let col = Tensor::from_vec(vec![4.0, 5.0, 6.0], &[3, 1]);
        let dot = row.matmul(&col).unwrap();
        assert_eq!(dot.shape().dims(), &[1, 1]);
        assert_eq!(dot.to_vec(), vec![32.0]);
    }

    #[test]
    fn tensor_matmul_mismatch() {
        // inner dimensions do not match
        let a = Tensor::from_vec(vec![0.0; 6], &[2, 3]);
        let b = Tensor::from_vec(vec![0.0; 4], &[2, 2]);
        assert!(matches!(
            a.matmul(&b),
            Err(TensorError::MatmulShapeMismatch { .. })
        ));

        // rank is not 2
        let v = Tensor::from_vec(vec![0.0; 3], &[3]);
        let m = Tensor::from_vec(vec![0.0; 9], &[3, 3]);
        assert!(matches!(
            v.matmul(&m),
            Err(TensorError::MatmulShapeMismatch { .. })
        ));
    }

    #[test]
    fn shape_unravel_index() {
        let s = Shape::new(&[2, 3, 4]);
        assert_eq!(s.unravel_index(0), vec![0, 0, 0]);
        assert_eq!(s.unravel_index(11), vec![0, 2, 3]);
        assert_eq!(s.unravel_index(12), vec![1, 0, 0]);
        assert_eq!(s.unravel_index(17), vec![1, 1, 1]);
        assert_eq!(s.unravel_index(23), vec![1, 2, 3]);
    }

    #[test]
    fn layout_transpose() {
        let layout = Layout::contiguous(Shape::new(&[2, 3]));
        let t = layout.transpose(0, 1).unwrap();
        assert_eq!(t.shape().dims(), &[3, 2]);
        assert_eq!(t.strides(), &[1, 3]);
        assert_eq!(t.start_offset(), 0);

        // axis out of range
        assert!(layout.transpose(0, 2).is_none());
    }

    #[test]
    fn tensor_transpose() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let t = a.transpose(0, 1).unwrap();
        assert_eq!(t.shape().dims(), &[3, 2]);
        assert_eq!(t.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(t.get(&[2, 0]), Some(3.0));
        assert_eq!(t.get(&[0, 1]), Some(4.0));

        // the original tensor is unaffected
        assert_eq!(a.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        // the view shares the same storage (no copy)
        assert!(Rc::ptr_eq(&a.storage, &t.storage));

        // transposing twice restores the original
        assert_eq!(t.transpose(0, 1).unwrap().to_vec(), a.to_vec());

        // axis out of range
        assert!(matches!(
            a.transpose(0, 2),
            Err(TensorError::InvalidDim { .. })
        ));
    }

    #[test]
    fn tensor_transpose_ops() {
        // a non-contiguous transposed tensor works with matmul / elementwise ops
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let at = a.transpose(0, 1).unwrap(); // [3,2]

        // A × Aᵀ = [[14, 32], [32, 77]]
        let c = a.matmul(&at).unwrap();
        assert_eq!(c.to_vec(), vec![14.0, 32.0, 32.0, 77.0]);

        // transposed view + broadcast: [3,2] + [2]
        let bias = Tensor::from_vec(vec![10.0, 20.0], &[2]);
        let d = at.add(&bias).unwrap();
        assert_eq!(d.to_vec(), vec![11.0, 24.0, 12.0, 25.0, 13.0, 26.0]);
    }

    #[test]
    fn layout_is_contiguous() {
        let layout = Layout::contiguous(Shape::new(&[2, 3]));
        assert!(layout.is_contiguous());

        let t = layout.transpose(0, 1).unwrap();
        assert!(!t.is_contiguous());

        // transposing twice is contiguous again
        assert!(t.transpose(0, 1).unwrap().is_contiguous());
    }

    #[test]
    fn tensor_reshape_contiguous() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let b = a.reshape(&vec![3, 2]).unwrap();
        assert_eq!(b.shape().dims(), &[3, 2]);
        assert_eq!(b.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(b.get(&[2, 1]), Some(6.0));

        // contiguous layout: shares the same storage
        assert!(Rc::ptr_eq(&a.storage, &b.storage));

        // flatten and add a leading axis
        assert_eq!(a.reshape(&vec![6]).unwrap().shape().dims(), &[6]);
        assert_eq!(
            a.reshape(&vec![1, 2, 3]).unwrap().shape().dims(),
            &[1, 2, 3]
        );
    }

    #[test]
    fn tensor_reshape_non_contiguous() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let t = a.transpose(0, 1).unwrap(); // logical order [1,4,2,5,3,6]

        let flat = t.reshape(&vec![6]).unwrap();
        assert_eq!(flat.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        // non-contiguous: must copy, no longer shares storage
        assert!(!Rc::ptr_eq(&t.storage, &flat.storage));

        let m = t.reshape(&vec![2, 3]).unwrap();
        assert_eq!(m.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn tensor_reshape_mismatch() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        assert!(matches!(
            a.reshape(&vec![4, 2]),
            Err(TensorError::ReshapeMismatch { .. })
        ));
    }

    #[test]
    fn tensor_sum_dim() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

        // along dim=1: sum each row
        let r = a.sum_dim(1, false).unwrap();
        assert_eq!(r.shape().dims(), &[2]);
        assert_eq!(r.to_vec(), vec![6.0, 15.0]);

        // along dim=0: sum each column
        let c = a.sum_dim(0, false).unwrap();
        assert_eq!(c.shape().dims(), &[3]);
        assert_eq!(c.to_vec(), vec![5.0, 7.0, 9.0]);

        // keep_dim=true: keep the reduced axis with length 1
        let k1 = a.sum_dim(1, true).unwrap();
        assert_eq!(k1.shape().dims(), &[2, 1]);
        assert_eq!(k1.to_vec(), vec![6.0, 15.0]);
        let k0 = a.sum_dim(0, true).unwrap();
        assert_eq!(k0.shape().dims(), &[1, 3]);
        assert_eq!(k0.to_vec(), vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn tensor_sum_dim_3d_and_view() {
        // 3-D: [2,2,3], data 1..=12
        let data: Vec<f32> = (1..=12).map(|x| x as f32).collect();
        let a = Tensor::from_vec(data, &[2, 2, 3]);
        assert_eq!(a.sum_dim(0, false).unwrap().to_vec(), vec![8.0, 10.0, 12.0, 14.0, 16.0, 18.0]);
        assert_eq!(a.sum_dim(1, false).unwrap().to_vec(), vec![5.0, 7.0, 9.0, 17.0, 19.0, 21.0]);
        assert_eq!(a.sum_dim(2, false).unwrap().to_vec(), vec![6.0, 15.0, 24.0, 33.0]);
        assert_eq!(a.sum_dim(2, false).unwrap().shape().dims(), &[2, 2]);

        // non-contiguous transposed view: [3,2], logical content [[1,4],[2,5],[3,6]]
        let m = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let t = m.transpose(0, 1).unwrap();
        assert_eq!(t.sum_dim(1, false).unwrap().to_vec(), vec![5.0, 7.0, 9.0]);
        assert_eq!(t.sum_dim(0, false).unwrap().to_vec(), vec![6.0, 15.0]);
    }

    #[test]
    fn tensor_sum_dim_errors_and_broadcast() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        assert!(matches!(
            a.sum_dim(2, false),
            Err(TensorError::DimOutOfRange { dim: 2, rank: 2 })
        ));

        // keep_dim=true result broadcasts back: subtract each row's sum from that row
        let s = a.sum_dim(1, true).unwrap(); // [2,1]
        let d = a.sub(&s).unwrap();
        assert_eq!(d.shape().dims(), &[2, 3]);
        assert_eq!(d.to_vec(), vec![-5.0, -4.0, -3.0, -11.0, -10.0, -9.0]);
    }

    #[test]
    fn tensor_batch_matmul() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]);
        let b = Tensor::from_vec(vec![1.0, 0.0, 0.0, 2.0], &[2, 2, 1]);

        let out = a.batch_matmul(&b).unwrap();
        assert_eq!(out.shape().dims(), &[2, 2, 1]);
        assert_eq!(out.to_vec(), vec![1.0, 3.0, 12.0, 16.0]);
    }

    #[test]
    fn tensor_batch_matmul_shape_mismatch() {
        let a = Tensor::from_vec(vec![0.0; 2], &[2, 1, 1]);
        let b = Tensor::from_vec(vec![0.0], &[1, 1, 1]);
        assert!(matches!(a.batch_matmul(&b), Err(TensorError::MatmulShapeMismatch { .. })));

        let empty_a = Tensor::from_vec(vec![], &[0, 2, 3]);
        let empty_b = Tensor::from_vec(vec![], &[0, 2, 1]);
        assert!(matches!(empty_a.batch_matmul(&empty_b), Err(TensorError::MatmulShapeMismatch { .. })));
    }

    #[test]
    fn tensor_batch_matrix() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]);
        let matrix = a.batch_matrix(1).unwrap();
        assert_eq!(matrix.shape().dims(), &[2, 2]);
        assert_eq!(matrix.to_vec(), vec![5.0, 6.0, 7.0, 8.0]);
        assert!(Rc::ptr_eq(&a.storage, &matrix.storage));

        let flat = matrix.reshape(&vec![4]).unwrap();
        assert_eq!(flat.to_vec(), vec![5.0, 6.0, 7.0, 8.0]);
        assert!(Rc::ptr_eq(&a.storage, &flat.storage));
    }

    #[test]
    fn tensor_batch_matrix_transposed() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]);
        let transposed = a.transpose(0, 2).unwrap();
        let matrix = transposed.batch_matrix(1).unwrap();
        assert_eq!(matrix.to_vec(), vec![2.0, 6.0, 4.0, 8.0]);
    }

    #[test]
    fn tensor_max_dim() {
        let a = Tensor::from_vec(vec![-3.0, -1.0, -2.0, 4.0, 0.0, 2.0], &[2, 3]);

        let reduced = a.max_dim(1, false).unwrap();
        assert_eq!(reduced.shape().dims(), &[2]);
        assert_eq!(reduced.to_vec(), vec![-1.0, 4.0]);

        let kept = a.max_dim(1, true).unwrap();
        assert_eq!(kept.shape().dims(), &[2, 1]);
        assert_eq!(kept.to_vec(), vec![-1.0, 4.0]);
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-5, "{a} is not close to {e}");
        }
    }

    #[test]
    fn tensor_softmax_large_logits() {
        let a = Tensor::from_vec(vec![1000.0, 1001.0, 1002.0, -1000.0, -1002.0, -1001.0], &[2, 3]);
        let out = a.softmax(1).unwrap();
        assert_eq!(out.shape().dims(), &[2, 3]);
        assert_close(
            &out.to_vec(),
            &[0.09003057, 0.24472848, 0.66524094, 0.66524094, 0.09003057, 0.24472848],
        );
        assert_close(&out.sum_dim(1, false).unwrap().to_vec(), &[1.0, 1.0]);
    }

    #[test]
    fn tensor_exp_sqrt() {
        let a = Tensor::from_vec(vec![0.0, 1.0, 2.0, -1.0], &[2, 2]);
        let e = a.exp();
        assert_eq!(e.shape().dims(), &[2, 2]);
        assert_close(&e.to_vec(), &[1.0, std::f32::consts::E, 7.389056, 0.36787945]);

        let b = Tensor::from_vec(vec![0.0, 1.0, 4.0, 9.0], &[4]);
        assert_eq!(b.sqrt().to_vec(), vec![0.0, 1.0, 2.0, 3.0]);

        // works on a non-contiguous view and keeps its logical order
        let m = Tensor::from_vec(vec![1.0, 4.0, 9.0, 16.0, 25.0, 36.0], &[2, 3]);
        let t = m.transpose(0, 1).unwrap(); // logical [1,16,4,25,9,36]
        assert_eq!(t.sqrt().to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(t.sqrt().shape().dims(), &[3, 2]);

        // sqrt of a negative number is NaN (f32 behaviour)
        assert!(Tensor::from_vec(vec![-1.0], &[1]).sqrt().to_vec()[0].is_nan());
    }

    #[test]
    fn tensor_mean_dim() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

        let r = a.mean_dim(1, false).unwrap();
        assert_eq!(r.shape().dims(), &[2]);
        assert_close(&r.to_vec(), &[2.0, 5.0]);

        let c = a.mean_dim(0, false).unwrap();
        assert_eq!(c.shape().dims(), &[3]);
        assert_close(&c.to_vec(), &[2.5, 3.5, 4.5]);

        let k = a.mean_dim(1, true).unwrap();
        assert_eq!(k.shape().dims(), &[2, 1]);

        // consistent with sum_dim / length of the axis, on a view and in 3-D
        let t = a.transpose(0, 1).unwrap(); // [3,2]
        let data: Vec<f32> = (1..=12).map(|x| x as f32).collect();
        let cube = Tensor::from_vec(data, &[2, 2, 3]);
        for (tensor, len_by_dim) in [(&t, [3.0f32, 2.0]), (&cube, [2.0, 2.0])] {
            for dim in 0..2 {
                let mean = tensor.mean_dim(dim, false).unwrap().to_vec();
                let sum = tensor.sum_dim(dim, false).unwrap().to_vec();
                let expected: Vec<f32> = sum.iter().map(|s| s / len_by_dim[dim]).collect();
                assert_close(&mean, &expected);
            }
        }

        assert!(matches!(
            a.mean_dim(2, false),
            Err(TensorError::DimOutOfRange { dim: 2, rank: 2 })
        ));
    }

    #[test]
    fn tensor_layer_norm_style() {
        // (x - mean) / sqrt(var + eps): uses broadcast, mean_dim(keep_dim) and sqrt together
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 6.0, 8.0], &[2, 3]);
        let mean = x.mean_dim(1, true).unwrap(); // [2,1]
        let diff = x.sub(&mean).unwrap();
        let var = diff.mul(&diff).unwrap().mean_dim(1, true).unwrap();
        let out = diff.div(&var.add_scalar(1e-5).sqrt()).unwrap();
        assert_eq!(out.shape().dims(), &[2, 3]);
        // each row now has mean ~0 and variance ~1
        let row_means = out.mean_dim(1, false).unwrap().to_vec();
        assert_close(&row_means, &[0.0, 0.0]);
        let row_vars = out.mul(&out).unwrap().mean_dim(1, false).unwrap().to_vec();
        for v in row_vars {
            assert!((v - 1.0).abs() < 1e-3);
        }
    }
}
