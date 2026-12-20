#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    U32,
    I64
}

impl DType {
    pub  fn size_in_bytes(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::U32 => 4,
            DType::I64 => 8,
        }
    }
}

#[derive(Debug, Clone,Copy, PartialEq, Eq)]

pub enum Device {
    Cpu,
    Metal,
}

#[derive(Debug, Clone, PartialEq , Eq)]
pub enum  TensorError {
    BroadcastMismatch {lhs: Shape, rhs: Shape},
    DTypeMismatch {lhs: DType, rhs: DType},
    DeviceMismatch {lhs: Device, rhs: Device},
}

#[derive(Debug, Clone)]
pub enum CpuStorage {
    F32(Vec<f32>)
}

#[derive(Debug, Clone)]
pub struct Tensor {
    storage: CpuStorage,
    layout: Layout,
    dtype: DType,
    device: Device,
}

impl Tensor{
    pub fn from_vec(data:Vec<f32>, shape: &[usize]) -> Self {
        let shape = Shape::new(shape);
        assert_eq!(data.len(), shape.elem_count());

        Self {
            storage: CpuStorage::F32(data),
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
        match &self.storage {
            CpuStorage::F32(data) => data.clone(),
        }
    }

    pub fn get(&self, index: &[usize]) -> Option<f32> {
        let offset = self.layout.index_to_offset(index)?;

        match &self.storage {
            CpuStorage::F32(data)=> data.get(offset).copied(),
        }
    }

    pub fn elementwise(&self, other:&Tensor, op: impl Fn(f32, f32) -> f32) -> Result<Tensor, TensorError> {
        if self.dtype != other.dtype {
            return Err(
                TensorError::DTypeMismatch { lhs: self.dtype, rhs: other.dtype }
            );
        }

        if self.device != other.device {
            return Err(
                TensorError::DeviceMismatch { lhs: self.device, rhs: other.device }
            );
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

        match (&self.storage, &other.storage) {
            (CpuStorage::F32(a), CpuStorage::F32(b)) => {
                let out_dims = out_shape.dims();
                let out_strides = out_shape.strides();
                let a_strides = self.layout.broadcast_strides(&out_shape);
                let b_strides = other.layout.broadcast_strides(&out_shape);

                let mut data = Vec::with_capacity(out_shape.elem_count());

                for flat in 0..out_shape.elem_count() {
                    let mut offset_a = self.layout.start_offset();
                    let mut offset_b = other.layout.start_offset();

                    for d in 0..out_shape.rank() {
                        let coord = (flat / out_strides[d]) % out_dims[d];
                        offset_a += coord * a_strides[d];
                        offset_b += coord * b_strides[d];
                    }

                    data.push(op(a[offset_a], b[offset_b]));
                }

                Ok(Tensor::from_vec(data, out_dims))
            }
        }
    }
    pub fn add (&self, other:&Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |x,y| x + y)
    }

    pub fn mul (&self, other:&Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |x,y| x * y)
    }

    pub fn sub(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |x,y| x-y)
    }

    pub fn div(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |x, y| x/y)
    }

    fn map_elements(&self, f: impl Fn(f32) -> f32) -> Tensor {
        match &self.storage {
            CpuStorage::F32(data) => {
                let out = data.iter().map(|x: &f32| f(*x)).collect() ;
                Tensor::from_vec(out, self.shape().dims())
            }
        }
    } 

    pub fn add_scalar(&self, scalar: f32) -> Tensor {
        self.map_elements(|x| x + scalar)
    }

    pub fn mul_scalar(&self, scalar: f32) -> Tensor {
        self.map_elements(|x| x * scalar)
    }
 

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

    pub fn rank(&self) -> usize{
        self.0.len()
    }

    pub fn elem_count (&self) -> usize {
        self.0.iter().product()
    }

    pub fn strides(&self) -> Vec<usize> {
        let mut strides  = vec![1; self.rank()]; // 【1，1，1
        for i in (1..self.rank()).rev() {
            strides[i  - 1] = strides[i] * self.0[i] // strides [1] = strides[2] * self.0[2]
        }
        strides
    }

    pub fn broadcast_shape(&self, other: &Shape) -> Option<Shape> {
        let rank = self.rank().max(other.rank());
        let mut dims = Vec::with_capacity(rank);

        for i in 0..rank {
            let a = if i < rank - self.rank() { // i = 0 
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
        Self { shape, strides, offset: 0 }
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
            if i >=dims[dim] {
                return  None;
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
            if self.shape.dims()[i] != 1{
                out[d] = self.strides[i];
            }
        }

        out
     }
}

#[cfg(test)]
mod tests {
    use std::vec;

use super::*;
    #[test]
    fn shape_basics() {
        let s = Shape::new(&[2,3,4]);
        assert_eq!(s.rank(),3);
        assert_eq!(s.elem_count(),24);
        assert_eq!(s.dims(), &[2,3,4]);
    }

    #[test]
    fn dtype_sizes() {
        assert_eq!(DType::F32.size_in_bytes(),4);
        assert_eq!(DType::F16.size_in_bytes(),2);
        assert_eq!(DType::U32.size_in_bytes(), 4);
        assert_eq!(DType::I64.size_in_bytes(), 8);
    }

    #[test]
    fn shape_strides() {
        let s = Shape::new(&[2,3,4]);
        assert_eq!(s.strides(), vec![12,4,1]);
        assert_eq!(s.elem_count(), 24);
        assert_eq!(Shape::new(&[]).strides(), Vec::<usize>::new());
        assert_eq!(Shape::new(&[]).elem_count(), 1);
    }

    #[test]
    fn layout_contiguous() {
        let layout = Layout::contiguous(Shape::new(&[2,3,4]));
        assert_eq!(layout.shape.rank(),3);
        assert_eq!(layout.strides(), &[12,4,1]);
        assert_eq!(layout.start_offset(), 0 );

    }

    #[test]
    fn tensor_basics() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape = &[2,3];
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

        assert_eq!(t.get(&[2, 0]), None);   // 第 0 维越界
        assert_eq!(t.get(&[0, 3]), None);   // 第 1 维越界
        assert_eq!(t.get(&[0]), None);      // 下标个数不对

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

        // 原张量没有被移动或修改
        assert_eq!(a.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
    #[test]
    fn tensor_mul() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], &[2, 2]);

        let c = a.mul(&b).unwrap();

        assert_eq!(c.to_vec(), vec![10.0, 40.0, 90.0, 160.0]);
        assert_eq!(c.shape().dims(), &[2, 2]);

        // 原张量没有被修改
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

        // 原张量不变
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

        // 标量 [] 广播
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
}
